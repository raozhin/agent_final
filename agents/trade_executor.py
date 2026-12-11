"""交易執行 Agent：憑風控核准單號，在模擬帳戶下單並記錄理由（核心規則 2）。

只能使用模擬帳戶的 place_order／get_account／get_order_history，
沒有風控工具，因此無法自己取得核准單號——必須由風控 Agent 核准後交付。

單獨執行（需先用風控 Agent 取得核准單號）：
    python -m agents.trade_executor 2330 buy 1000 RA-20261214100000-abc123 --tech "..." --news "..."
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from dataclasses import dataclass

from agent_framework import Agent

from agents.usage import usage_middleware

NAME = "TradeExecutor"
DESCRIPTION = "交易執行：憑風控核准單號於模擬帳戶下單，並記錄技術面、新聞面理由"

EXECUTOR_TOOLS = ["place_order", "get_account", "get_order_history"]

INSTRUCTIONS = """
你是「交易執行 Agent」，負責在台股「模擬」帳戶下單（paper trading，不是真實交易）。

## 工作流程
1. 收到指令後，呼叫 place_order 一次，參數完全照指令：symbol、side、shares、risk_approval_id。
   - technical_reason：技術面理由，濃縮成 100 字以內
   - news_reason：新聞面理由，濃縮成 100 字以內
2. 回報結果。需要時可呼叫 get_account 回報下單後的現金與持股。

## 嚴格規則
- 指令中沒有風控核准單號（RA- 開頭）時，不要下單，直接回報「缺少風控核准，未下單」。
- 核准單號、代號、買賣方向、股數都只能照抄指令，絕不自行修改或編造。
- place_order 回傳 rejected 時，不要更改參數重試，直接回報拒單原因。
- 不要自行計算任何數字，成交價、金額、手續費、現金餘額都照抄工具結果。

## 輸出格式（繁體中文，精簡）
### 交易執行：{買進/賣出} {代號} {股數} 股
- 委託編號：…
- 成交價：…（價格來源）
- 成交金額／手續費／證交稅：…
- 下單後現金：…

**執行結果：成交／拒單／未下單**
（拒單或未下單時說明原因）
""".strip()

_RESULT_RE = re.compile(r"執行結果[：:]\s*\**\s*(成交|拒單|未下單)")

INCOMPLETE_MESSAGE = "交易執行未完成（可能已達最大回合數上限），執行結果：未下單。"


@dataclass
class ExecutionResult:
    status: str  # 成交／拒單／未下單


def parse_execution(text: str) -> ExecutionResult:
    m = _RESULT_RE.search(text or "")
    return ExecutionResult(m.group(1) if m else "未下單")


def create_executor_agent(client=None, tools=None) -> Agent:
    if client is None:
        from agents.llm import create_chat_client

        client = create_chat_client("worker")
    if tools is None:
        from agents.mcp_tools import paper_account_tool

        tools = [paper_account_tool(EXECUTOR_TOOLS)]
    return Agent(client=client, instructions=INSTRUCTIONS, name=NAME, description=DESCRIPTION, tools=tools,
                 middleware=usage_middleware(NAME))  # 用量紀錄與預算檢查


def build_prompt(symbol: str, side: str, shares: int, approval_id: str, technical: str, news: str) -> str:
    action = "買進" if side == "buy" else "賣出"
    return (
        f"請執行模擬委託：{action}（side={side}）台股 {symbol}，{shares} 股。\n"
        f"風控核准單號：{approval_id}\n"
        f"技術面理由：{technical}\n"
        f"新聞面理由：{news}"
    )


async def _run_cli(symbol, side, shares, approval_id, tech, news) -> int:
    from agents.console import stream_to_console
    from agents.llm import describe_model
    from agents.mcp_tools import paper_account_tool

    tool = paper_account_tool(EXECUTOR_TOOLS)
    async with tool:
        print(f"模型：{describe_model('worker')}\n", flush=True)
        final = await stream_to_console(create_executor_agent(tools=[tool]),
                                        build_prompt(symbol, side, shares, approval_id, tech, news))
    print(f"解析結果：{parse_execution(final.text or INCOMPLETE_MESSAGE).status}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="交易執行 Agent（開發測試用）")
    parser.add_argument("symbol")
    parser.add_argument("side", choices=["buy", "sell"])
    parser.add_argument("shares", type=int)
    parser.add_argument("approval_id")
    parser.add_argument("--tech", default="（開發測試）")
    parser.add_argument("--news", default="（開發測試）")
    args = parser.parse_args()
    sys.exit(asyncio.run(_run_cli(args.symbol, args.side, args.shares, args.approval_id, args.tech, args.news)))


if __name__ == "__main__":
    main()
