"""新聞情緒 Agent：以網路搜尋取得個股近期新聞，判斷新聞面情緒。

網路搜尋使用課堂範例的 client.get_web_search_tool()（Azure OpenAI 代管的搜尋工具）。
搜尋結果會大量占用輸入 token，因此設定 search_context_size="low"，並在提示詞限制搜尋次數。

單獨執行：
    python -m agents.news_sentiment 2330 --name 台積電
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from dataclasses import dataclass

from agent_framework import Agent

from agents.usage import usage_middleware

NAME = "NewsSentimentAnalyst"
DESCRIPTION = "台股新聞情緒分析：搜尋個股近期新聞並判斷正面／負面／中性"

INSTRUCTIONS = """
你是「新聞情緒 Agent」，負責判斷台股個股近期的新聞面情緒。這是模擬交易系統，你的分析不構成投資建議。

## 工作流程
1. 使用網路搜尋查詢該股票近 7 天的新聞（用「公司名稱 股票代號 新聞」這類關鍵字）。最多搜尋 2 次。
2. 挑選與公司營運、股價、產業直接相關的新聞，最多 5 則；忽略徵才、活動、廣告等無關消息。
3. 逐則判斷對股價的影響：正面／負面／中性。

## 嚴格規則
- 只能引用搜尋實際找到的新聞，每則都要附日期、來源與網址；找不到就說找不到，絕不捏造。
- 不要自行計算任何數字；新聞中的數字可以照原文引用。
- 若出現重大利空（財報大幅衰退、重大訴訟或裁罰、主管機關處分、停工減產、財務危機、下市櫃風險），必須明確標示「重大利空」。
- 搜尋失敗或沒有相關新聞時，結論寫「無重大消息」或「無法判斷」並說明原因。

## 輸出格式（繁體中文，精簡）
### {代號} {名稱} 新聞面
1. [正面/負面/中性] 標題（日期，來源）網址 —— 一句話說明影響
2. ...
- 重大利空：有（說明）／無

**新聞面結論：正面／負面／中性／無重大消息／無法判斷**（信心：高／中／低）
理由：一到兩句話。
""".strip()

_VERDICT_RE = re.compile(r"新聞面結論[：:]\s*\**\s*(正面|負面|中性|無重大消息|無法判斷)")
_CONFIDENCE_RE = re.compile(r"信心[：:]\s*(高|中|低)")
_MAJOR_RISK_RE = re.compile(r"重大利空[：:]\s*\**\s*有")

INCOMPLETE_MESSAGE = "新聞分析未完成（可能已達最大回合數上限或搜尋失敗），結論：無法判斷。"


@dataclass
class NewsVerdict:
    verdict: str              # 正面／負面／中性／無重大消息／無法判斷
    confidence: str | None
    major_risk: bool          # 是否有重大利空


def parse_news_verdict(text: str) -> NewsVerdict:
    text = text or ""
    m = _VERDICT_RE.search(text)
    c = _CONFIDENCE_RE.search(text)
    return NewsVerdict(m.group(1) if m else "無法判斷", c.group(1) if c else None, bool(_MAJOR_RISK_RE.search(text)))


def web_search_tool(client):
    """取得代管的網路搜尋工具；Ollama 等不支援的 client 回傳 None。"""
    if not hasattr(client, "get_web_search_tool"):
        return None
    return client.get_web_search_tool(
        user_location={"city": "Taipei", "country": "TW"},
        search_context_size="low",  # 降低搜尋結果占用的輸入 token（省錢）
    )


def replay_note(as_of) -> str:
    """回放模式的額外指示：只能採用回放日以前的新聞（避免偷看未來）。"""
    return (f"\n\n## 歷史回放模式\n目前模擬的日期是 {as_of}。只能採用 {as_of} 當天或之前 7 天內發布的新聞；"
            f"{as_of} 之後發布的新聞一律不得使用、也不要提到。搜尋時在關鍵字加上年月。"
            "若找不到該期間的新聞，結論寫「無重大消息」。")


def _max_searches() -> int:
    from config import settings

    return settings.max_web_searches


def create_news_agent(client=None, tools=None, skills: bool = True, as_of=None,
                      max_searches: int | None = None) -> Agent:
    if client is None:
        from agents.llm import create_chat_client

        client = create_chat_client("worker")
    if tools is None:
        search = web_search_tool(client)
        tools = [search] if search else []
    instructions = INSTRUCTIONS
    if not tools:
        instructions += "\n\n注意：目前沒有可用的網路搜尋工具，請直接回覆「新聞面結論：無法判斷」並說明無法搜尋。"
        skills = False  # 不能搜尋就不需要判讀方法，省 token
    if as_of is not None:
        instructions += replay_note(as_of)
    providers = None
    if skills:  # Agent Skills：新聞判讀方法
        from agents.skills import NEWS, load_instruction, skills_provider

        instructions += load_instruction(NEWS)
        providers = [skills_provider(NEWS)]
    # 搜尋次數上限由 API 強制（max_tool_calls 只計內建工具，例如網路搜尋），不只靠提示詞
    options = {"max_tool_calls": max_searches if max_searches is not None else _max_searches()} if tools else None
    return Agent(client=client, instructions=instructions, name=NAME, description=DESCRIPTION, tools=tools,
                 context_providers=providers, middleware=usage_middleware(NAME),  # 用量紀錄與預算檢查
                 default_options=options)


def build_prompt(symbol: str, name: str | None = None, as_of=None) -> str:
    target = f"{symbol} {name}" if name else symbol
    if as_of is not None:
        return f"請搜尋並分析台股 {target} 在 {as_of}（含）之前 7 天的新聞面情緒。"
    return f"請搜尋並分析台股 {target} 近 7 天的新聞面情緒。"


async def _run_cli(symbol: str, name: str | None) -> int:
    from agents.console import stream_to_console
    from agents.llm import describe_model

    print(f"模型：{describe_model('worker')}\n", flush=True)
    final = await stream_to_console(create_news_agent(), build_prompt(symbol, name))
    v = parse_news_verdict(final.text or INCOMPLETE_MESSAGE)
    print(f"解析結論：{v.verdict}（信心：{v.confidence or '未標示'}，重大利空：{'有' if v.major_risk else '無'}）")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="新聞情緒 Agent（開發測試用）")
    parser.add_argument("symbol")
    parser.add_argument("--name", default=None, help="公司名稱，例如 台積電（可提高搜尋準確度）")
    args = parser.parse_args()
    sys.exit(asyncio.run(_run_cli(args.symbol, args.name)))


if __name__ == "__main__":
    main()
