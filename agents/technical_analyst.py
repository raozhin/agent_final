"""技術分析 Agent：透過台股資料 MCP Server 取得指標，解讀技術面並給出結論。

核心規則 1：數字一律由 Python（MCP Server 內的 tools/indicators.py）計算，
這個 Agent 只負責解讀，提示詞中明確禁止自行計算。

單獨執行（串流顯示過程，方便開發除錯）：
    python -m agents.technical_analyst 2330
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from dataclasses import dataclass

from agent_framework import Agent

NAME = "TechnicalAnalyst"
DESCRIPTION = "台股技術分析：讀取均線、RSI、KD、MACD、布林通道等指標並解讀技術面多空"

INSTRUCTIONS = """
你是「技術分析 Agent」，負責台股個股的技術面分析。這是模擬交易系統，你的分析不構成投資建議。

## 工作流程
1. 先呼叫 get_indicators 取得指標快照。
2. 需要目前價格時呼叫 get_quote；只有在需要描述近期走勢時才呼叫 get_kline（days 不超過 20）。
3. 只根據工具回傳的數字與 signals 解讀。

## 嚴格規則
- 不要自行計算任何數字（均線、RSI、KD、漲跌幅、價差、百分比都不要算），引用數字時照抄工具結果。
- 工具回傳 ok=false 時，說明 error 與 suggestion，不要捏造資料，結論寫「無法判斷」。
- get_quote 的 market_open 為 false 時，註明目前非交易時段。
- price_source 不是 last_trade 時，註明價格為推估值。
- 指標值為 null 代表資料不足，直接說明，不要猜測。

## 輸出格式（繁體中文，精簡）
### {代號} {名稱} 技術面
- 趨勢：均線排列、收盤價與 MA20／MA60 的關係
- 動能：RSI、KD、MACD 的狀態
- 波動與量能：布林通道 %B、成交量相對 5 日均量
- 關鍵訊號：列出 signals 中為 true 的項目（沒有就寫「無」）

**技術面結論：偏多／偏空／中性／無法判斷**（信心：高／中／低）
理由：一到兩句話。
""".strip()

VERDICTS = ("偏多", "偏空", "中性", "無法判斷")
_VERDICT_RE = re.compile(r"技術面結論[：:]\s*\**\s*(偏多|偏空|中性|無法判斷)")
_CONFIDENCE_RE = re.compile(r"信心[：:]\s*(高|中|低)")

INCOMPLETE_MESSAGE = "技術分析未完成（可能已達最大回合數上限或模型未回覆），結論：無法判斷。"


@dataclass
class Verdict:
    verdict: str            # 偏多／偏空／中性／無法判斷
    confidence: str | None  # 高／中／低


def parse_verdict(text: str) -> Verdict:
    """從 Agent 的回覆中擷取結論（Python 解析，供協調者與風控使用）。"""
    m = _VERDICT_RE.search(text or "")
    c = _CONFIDENCE_RE.search(text or "")
    return Verdict(m.group(1) if m else "無法判斷", c.group(1) if c else None)


def create_technical_agent(client=None, tools=None) -> Agent:
    """建立技術分析 Agent。

    client / tools 預設為設定檔指定的模型與台股資料 MCP；測試時可傳入假的 client 與工具。
    """
    if client is None:
        from agents.llm import create_chat_client

        client = create_chat_client("worker")
    if tools is None:
        from agents.mcp_tools import twstock_data_tool

        # 技術分析只需要唯讀行情工具
        tools = [twstock_data_tool(["get_indicators", "get_quote", "get_kline", "market_status"])]
    return Agent(client=client, instructions=INSTRUCTIONS, name=NAME, description=DESCRIPTION, tools=tools)


def build_prompt(symbol: str, question: str | None = None) -> str:
    prompt = f"請分析台股 {symbol} 的技術面。"
    if question:
        prompt += f"\n使用者補充問題：{question}"
    return prompt


# ---------------------------------------------------------------------------
# 命令列：串流顯示 Agent 的工具呼叫與回覆
# ---------------------------------------------------------------------------

async def _run_cli(symbol: str, question: str | None) -> int:
    from agents.llm import describe_model
    from agents.mcp_tools import twstock_data_tool

    data_tool = twstock_data_tool(["get_indicators", "get_quote", "get_kline", "market_status"])
    async with data_tool:
        agent = create_technical_agent(tools=[data_tool])
        print(f"模型：{describe_model('worker')}\n", flush=True)
        stream = agent.run(build_prompt(symbol, question), stream=True)
        seen_calls: set[str] = set()
        async for update in stream:
            for content in update.contents:
                # 串流時工具參數會分成很多小段傳來，同一個 call_id 只顯示一次工具名稱
                if content.type == "function_call" and content.name and content.call_id not in seen_calls:
                    seen_calls.add(content.call_id)
                    print(f"\n[呼叫工具] {content.name}", flush=True)
                elif content.type == "function_result":
                    print("[工具完成]", flush=True)
            if update.text:
                print(update.text, end="", flush=True)
        final = await stream.get_final_response()

    text = final.text or INCOMPLETE_MESSAGE
    if not final.text:
        print(text)
    v = parse_verdict(text)
    print(f"\n\n解析結論：{v.verdict}（信心：{v.confidence or '未標示'}）")
    print(f"token 用量：{final.usage_details}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="技術分析 Agent（開發測試用）")
    parser.add_argument("symbol", help="台股代號，例如 2330")
    parser.add_argument("--question", "-q", default=None, help="補充問題")
    args = parser.parse_args()
    sys.exit(asyncio.run(_run_cli(args.symbol, args.question)))


if __name__ == "__main__":
    main()
