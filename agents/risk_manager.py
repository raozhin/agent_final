"""風控 Agent：以程式計算的風控規則審核擬下的單，擁有否決權（核心規則 3）。

- 硬性規則（部位上限、現金、每日次數、禁止攤平）由 paper_account 的 check_order_risk 以程式檢查，
  全部通過才會發出核准單號；沒有核准單號，交易執行 Agent 無法下單。
- 風控 Agent 另外可依技術面、新聞面做「質性否決」：即使硬性規則通過，也可以不核准。

單獨執行：
    python -m agents.risk_manager 2330 buy 1000 --tech 偏多 --news 中性
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from dataclasses import dataclass

from agent_framework import Agent

from agents.usage import usage_middleware

NAME = "RiskManager"
DESCRIPTION = "風控審核：檢查部位上限、現金、停損規則，決定核准或否決交易"

RISK_TOOLS = ["check_order_risk", "check_positions_risk", "get_account"]

INSTRUCTIONS = """
你是「風控 Agent」，負責審核台股模擬交易的委託，你擁有否決權。這是模擬交易系統。

## 工作流程
1. 對擬下的單呼叫 check_order_risk（symbol、side、shares）。這是程式計算的硬性規則檢查。
2. 若 passed=false：結論為「否決」，逐條說明未通過的規則（照抄 checks 的 detail）。
   - 若只是買進股數超過上限，且 max_buy_shares 大於 0，你可以改用 max_buy_shares 再呼叫一次 check_order_risk（只能重試一次）。
3. 若 passed=true，再做質性判斷，以下任一情況要「否決」：
   - 買單，但技術面結論為「偏空」
   - 買單，但新聞面結論為「負面」或有「重大利空」
   - 買單，但技術面為「無法判斷」（新聞面「無法判斷」不單獨構成否決，例如搜尋失敗）
   賣單（特別是觸發停損時）原則上核准，以控制風險為優先。
4. 需要了解整體持股時可呼叫 check_positions_risk 或 get_account。

## 嚴格規則
- 不要自行計算任何數字，比例與金額照抄工具結果。
- 核准單號只能照抄 check_order_risk 回傳的 approval_id，絕不自行編造。
- 結論為「否決」時，不要輸出任何核准單號。
- 若有 warnings（例如非交易時段、價格非即時），要一併列出。

## 輸出格式（繁體中文，精簡）
### 風控審核：{買進/賣出} {代號} {股數} 股
- 硬性規則：逐條列出 checks（✅/❌ + detail）
- 質性判斷：一到兩句
- 注意事項：warnings（沒有就寫「無」）

**風控結論：核准／否決**
核准單號：RA-xxxx（只有核准時才寫）
核准股數：xxxx（只有核准時才寫）
""".strip()

_DECISION_RE = re.compile(r"風控結論[：:]\s*\**\s*(核准|否決)")
_APPROVAL_RE = re.compile(r"核准單號[：:]\s*`?(RA-\d{14}-[0-9a-f]{6})`?")
_SHARES_RE = re.compile(r"核准股數[：:]\s*([\d,]+)")

INCOMPLETE_MESSAGE = "風控審核未完成（可能已達最大回合數上限），依規定視為否決。"


@dataclass
class RiskDecision:
    approved: bool
    approval_id: str | None
    shares: int | None


def parse_risk_decision(text: str) -> RiskDecision:
    """解析風控結論。結論不是「核准」或缺少合法格式的核准單號，一律視為否決（保守原則）。"""
    text = text or ""
    m = _DECISION_RE.search(text)
    approval = _APPROVAL_RE.search(text)
    shares = _SHARES_RE.search(text)
    approved = bool(m and m.group(1) == "核准" and approval)
    return RiskDecision(
        approved=approved,
        approval_id=approval.group(1) if approved else None,
        shares=int(shares.group(1).replace(",", "")) if approved and shares else None,
    )


def create_risk_agent(client=None, tools=None, skills: bool = True) -> Agent:
    if client is None:
        from agents.llm import create_chat_client

        client = create_chat_client("worker")
    if tools is None:
        from agents.mcp_tools import paper_account_tool

        tools = [paper_account_tool(RISK_TOOLS)]
    instructions, providers = INSTRUCTIONS, None
    if skills:  # Agent Skills：交易策略規則（第 3 節為質性否決標準）
        from agents.skills import STRATEGY, load_instruction, skills_provider

        instructions += load_instruction(STRATEGY)
        providers = [skills_provider(STRATEGY)]
    return Agent(client=client, instructions=instructions, name=NAME, description=DESCRIPTION, tools=tools,
                 context_providers=providers, middleware=usage_middleware(NAME))  # 用量紀錄與預算檢查


def build_prompt(symbol: str, side: str, shares: int, technical: str, news: str) -> str:
    action = "買進" if side == "buy" else "賣出"
    return (
        f"請審核這筆擬下的單：{action}（side={side}）台股 {symbol}，{shares} 股。\n"
        f"技術面摘要：{technical}\n"
        f"新聞面摘要：{news}"
    )


async def _run_cli(symbol: str, side: str, shares: int, tech: str, news: str) -> int:
    from agents.console import stream_to_console
    from agents.llm import describe_model
    from agents.mcp_tools import paper_account_tool

    tool = paper_account_tool(RISK_TOOLS)
    async with tool:
        print(f"模型：{describe_model('worker')}\n", flush=True)
        final = await stream_to_console(create_risk_agent(tools=[tool]), build_prompt(symbol, side, shares, tech, news))
    d = parse_risk_decision(final.text or INCOMPLETE_MESSAGE)
    print(f"解析結論：{'核准' if d.approved else '否決'}，單號 {d.approval_id}，股數 {d.shares}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="風控 Agent（開發測試用）")
    parser.add_argument("symbol")
    parser.add_argument("side", choices=["buy", "sell"])
    parser.add_argument("shares", type=int)
    parser.add_argument("--tech", default="技術面結論：中性", help="技術面摘要")
    parser.add_argument("--news", default="新聞面結論：無重大消息", help="新聞面摘要")
    args = parser.parse_args()
    sys.exit(asyncio.run(_run_cli(args.symbol, args.side, args.shares, args.tech, args.news)))


if __name__ == "__main__":
    main()
