"""自建 MCP Server 的連線設定（以 stdio 子行程啟動）。

寫法參考課堂範例的 MCPStdioTool。每個 Agent 只開放它需要的工具（allowed_tools），
例如技術分析 Agent 只能讀取行情，不能下單。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from agent_framework import MCPStdioTool

ROOT = Path(__file__).resolve().parents[1]
TWSTOCK_SERVER = ROOT / "mcp_servers" / "twstock_data" / "server.py"
PAPER_ACCOUNT_SERVER = ROOT / "mcp_servers" / "paper_account" / "server.py"

# 台股資料 Server 的全部工具（皆為唯讀）
TWSTOCK_TOOLS = ["market_status", "get_quote", "get_quotes", "get_kline", "get_indicators", "get_daily_summary"]
# 模擬帳戶 Server 的工具
ACCOUNT_READ_TOOLS = ["get_account", "get_order_history"]
ACCOUNT_ALL_TOOLS = [*ACCOUNT_READ_TOOLS, "place_order"]


def _stdio_tool(name: str, script: Path, description: str, allowed_tools: list[str]) -> MCPStdioTool:
    return MCPStdioTool(
        name=name,
        command=sys.executable,              # 使用目前虛擬環境的 Python
        args=[str(script)],
        env=dict(os.environ),                # 把 .env 載入的設定傳給子行程
        description=description,
        allowed_tools=allowed_tools,
        load_prompts=False,                  # 自建 Server 沒有提供 prompts
    )


def twstock_data_tool(allowed_tools: list[str] | None = None) -> MCPStdioTool:
    """台股資料 MCP（報價、K 線、指標、交易時段、盤後資料）。"""
    return _stdio_tool(
        "twstock_data",
        TWSTOCK_SERVER,
        "台股資料：即時報價、日 K、技術指標、交易時段、證交所盤後資料",
        allowed_tools or TWSTOCK_TOOLS,
    )


def paper_account_tool(allowed_tools: list[str] | None = None) -> MCPStdioTool:
    """模擬帳戶 MCP（持倉、損益、委託紀錄；place_order 只開放給交易執行 Agent）。"""
    return _stdio_tool(
        "paper_account",
        PAPER_ACCOUNT_SERVER,
        "台股模擬帳戶：現金、持股、損益、委託紀錄與模擬下單",
        allowed_tools or ACCOUNT_READ_TOOLS,
    )
