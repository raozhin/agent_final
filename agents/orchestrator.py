"""協調者 Agent（Orchestrator）。

兩種角色：
1. 交易流程中的「決策者」：讀取技術面與新聞面報告，以結構化輸出（TradeDecision）決定 buy / sell / hold。
   是否真的下單、下幾股，由 agents/workflow.py 的程式關卡決定。
2. 與使用者「多輪對話」的入口（ChatOrchestrator）：
   - 技術分析、新聞情緒 Agent 以 as_tool() 包成工具（同課堂範例 weather_agent.as_tool 寫法）
   - 查帳戶、巡檢持股、執行完整交易流程為函數工具
   - 協調者本身不能直接下單；下單只能透過交易流程（含風控與人工確認）

單獨執行多輪對話：
    python -m agents.orchestrator
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Literal

from agent_framework import Agent
from pydantic import BaseModel, Field

from agents.usage import usage_middleware

# ---------------------------------------------------------------------------
# 1. 交易決策（結構化輸出）
# ---------------------------------------------------------------------------


class TradeDecision(BaseModel):
    """協調者的交易決策。股數不在這裡決定（由程式依風控規則計算）。"""

    action: Literal["buy", "sell", "hold"] = Field(description="buy 買進、sell 賣出、hold 觀望")
    confidence: Literal["高", "中", "低"] = Field(description="對此決策的信心")
    rationale: str = Field(description="兩句話以內的決策理由，需同時提到技術面與新聞面")


DECISION_INSTRUCTIONS = """
你是台股模擬交易系統的「協調者」，負責綜合技術分析與新聞情緒報告，做出 buy / sell / hold 決策。
這是模擬交易，重點是可解釋、保守的決策，不是追求報酬。

## 決策原則
- 依 trading-strategy 技能的決策矩陣（未持有／已持有兩張表）決定 buy / sell / hold。
- 無論技能內容為何：沒有持股時不能 sell；技術面「無法判斷」時 hold（新聞面無法判斷時依技能規則）。

## 規則
- 你不決定股數與價格（由程式依風控規則計算），也不要自行計算任何數字。
- rationale 用繁體中文，兩句話以內，要同時提到技術面與新聞面的依據。
""".strip()


def build_decision_prompt(symbol: str, name: str | None, position_note: str | None,
                          technical_text: str, news_text: str, user_note: str | None = None) -> str:
    parts = [
        f"標的：{symbol} {name or ''}".strip(),
        f"目前持股：{position_note or '未持有'}",
        f"\n【技術分析報告】\n{technical_text}",
        f"\n【新聞情緒報告】\n{news_text}",
    ]
    if user_note:
        parts.append(f"\n【使用者補充】\n{user_note}")
    parts.append("\n請做出 buy / sell / hold 決策。")
    return "\n".join(parts)


def create_decision_agent(client=None, skills: bool = True) -> Agent:
    if client is None:
        from agents.llm import create_chat_client

        client = create_chat_client("orchestrator")  # 協調者可在 config 換成較強模型
    instructions, providers = DECISION_INSTRUCTIONS, None
    if skills:  # Agent Skills：交易策略規則
        from agents.skills import STRATEGY, load_instruction, skills_provider

        instructions += load_instruction(STRATEGY)
        providers = [skills_provider(STRATEGY)]
    return Agent(client=client, instructions=instructions, name="Orchestrator",
                 description="綜合技術面與新聞面做出交易決策", context_providers=providers,
                 middleware=usage_middleware("Orchestrator"))


# ---------------------------------------------------------------------------
# 2. 多輪對話的協調者
# ---------------------------------------------------------------------------

CHAT_INSTRUCTIONS = """
你是「台股模擬操盤系統」的協調者，用繁體中文和使用者對話。系統只做模擬交易（paper trading），不連接真實券商。

## 你可以使用的工具
- TechnicalAnalysis：詢問技術分析 Agent（個股技術面、指標解讀）
- NewsSentiment：詢問新聞情緒 Agent（個股近期新聞與情緒）
- get_account_overview：查詢模擬帳戶現金、持股、損益
- check_positions：巡檢持股是否觸發停損／停利
- run_trading_workflow：對一檔股票執行完整交易流程（技術面＋新聞面→決策→風控→人工確認→模擬下單）
- get_trade_history：查詢過去的成交／被拒委託，含每筆的技術面、新聞面與風控依據
- list_daily_reports、read_daily_report：列出與讀取自動模式的每日報告（data/reports）
- get_performance：試跑成績（報酬率、同期 0050、最大回撤、勝率、花費）
- 使用者問「之前為什麼買／賣某檔」「這兩週表現如何」時，用上面三類工具查紀錄後回答，引用紀錄中的理由與數字。

## 使用原則
- 使用者只是詢問技術面或新聞時，呼叫對應的分析工具即可，不要執行交易流程。
- 使用者要求「操作」「要不要買賣」「幫我下單」「完整分析」時，才呼叫 run_trading_workflow。
- 你無法直接下單；任何交易都必須經過 run_trading_workflow（其中有風控否決與人工確認）。
- 不要自行計算任何數字，數字一律引用工具結果。
- 回答精簡；最後提醒「模擬交易，不構成投資建議」只需在提到買賣建議時說一次。
""".strip()


class ChatOrchestrator:
    """多輪對話的協調者，持有子 Agent 與 MCP 連線，並保存對話 session。"""

    def __init__(self, workflow=None, emit=None, confirm=None, client=None,
                 technical_agent: Agent | None = None, news_agent: Agent | None = None):
        from agents import news_sentiment, technical_analyst
        from agents.workflow import TradingWorkflow

        self.workflow = workflow or TradingWorkflow.default()
        self.emit = emit
        self.confirm = confirm
        self._mcp_tools = []
        self.last_report = None

        if technical_agent is None:
            from agents.mcp_tools import twstock_data_tool

            tool = twstock_data_tool(["get_indicators", "get_quote", "get_kline", "market_status"])
            self._mcp_tools.append(tool)
            technical_agent = technical_analyst.create_technical_agent(tools=[tool])
        if news_agent is None:
            news_agent = news_sentiment.create_news_agent(as_of=self.workflow.replay_date())

        # 子 Agent 包成工具（課堂範例的 as_tool 寫法）
        tech_tool = technical_agent.as_tool(
            name="TechnicalAnalysis",
            description="技術分析 Agent：分析台股個股技術面（均線、RSI、KD、MACD、布林通道）",
            arg_name="query",
            arg_description="要分析的股票代號與問題，例如「2330 技術面如何？」",
        )
        news_tool = news_agent.as_tool(
            name="NewsSentiment",
            description="新聞情緒 Agent：搜尋台股個股近 7 天新聞並判斷情緒",
            arg_name="query",
            arg_description="股票代號與公司名稱，例如「2330 台積電」",
        )

        account = self.workflow.account

        async def get_account_overview() -> dict:
            """查詢模擬帳戶：現金、持股、未實現／已實現損益、總報酬率。"""
            return await account.get_account()

        async def check_positions() -> dict:
            """巡檢所有持股的損益百分比，以及是否觸發停損或停利。"""
            return await account.check_positions_risk()

        async def run_trading_workflow(symbol: str, note: str | None = None) -> str:
            """對一檔台股執行完整交易流程：技術面與新聞面分析 → 協調者決策 → 程式計算股數 →
            風控審核（可否決）→ 人工確認 → 模擬下單。symbol 為股票代號；note 為使用者補充說明（選填）。"""
            report = await self.workflow.run(symbol, note, emit=self.emit, confirm=self.confirm)
            self.last_report = report
            return report.summary_markdown()

        history_tools = self._history_tools(account)

        if client is None:
            from agents.llm import create_chat_client

            client = create_chat_client("orchestrator")
        from agents.skills import STRATEGY, skills_provider

        self.agent = Agent(
            client=client,
            instructions=CHAT_INSTRUCTIONS + "\n- 使用者詢問交易策略或規則時，先用 load_skill 載入 trading-strategy 技能再回答。",
            name="Orchestrator",
            tools=[tech_tool, news_tool, get_account_overview, check_positions, run_trading_workflow,
                   *history_tools],
            context_providers=[skills_provider(STRATEGY)],
            middleware=usage_middleware("OrchestratorChat"),
        )
        self.session = self.agent.create_session()  # 多輪對話：保存上下文

    @staticmethod
    def _history_tools(account, store=None, history=None) -> list:
        """查歷史紀錄的工具（檔案系統操作：讀取委託紀錄 JSON 與每日報告 Markdown）。"""
        import config
        from agents.autopilot import AutopilotStore, compute_performance

        def _store():
            return store or AutopilotStore.default()

        async def get_trade_history(symbol: str | None = None, limit: int = 10) -> dict:
            """查詢模擬帳戶過去的委託（最新在前），含每筆的技術面、新聞面理由與風控檢查結果。
            symbol 為股票代號（選填，省略時查全部）；limit 為筆數（1–50）。"""
            res = await account.get_order_history(limit=max(1, min(50, limit)), symbol=symbol)
            return res

        def list_daily_reports() -> dict:
            """列出自動模式產生的每日報告日期（目前模式：即時或回放）。"""
            folder = _store().reports_dir(config.settings.mode)
            days = sorted((p.stem for p in folder.glob("*.md") if p.stem != "summary"), reverse=True)
            return {"mode": config.settings.mode, "days": days[:60]}

        def read_daily_report(day: str) -> dict:
            """讀取某一天（YYYY-MM-DD）的自動模式每日報告全文。"""
            import re

            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day or ""):
                return {"ok": False, "error": "日期格式必須是 YYYY-MM-DD"}
            path = _store().reports_dir(config.settings.mode) / f"{day}.md"
            if not path.exists():
                return {"ok": False, "error": f"沒有 {day} 的報告，可先用 list_daily_reports 查有哪些日期"}
            return {"ok": True, "day": day, "content": path.read_text(encoding="utf-8")[:12000]}

        async def get_performance() -> dict:
            """試跑成績：總報酬率、同期 0050 報酬率、超額報酬、最大回撤、勝率、交易筆數、自動模式花費（程式計算）。"""
            hist = history
            if hist is None:
                from mcp_servers.twstock_data.server import TwStockService

                hist = TwStockService.default().history
            return await compute_performance(account, _store(), config.settings.mode, hist)

        return [get_trade_history, list_daily_reports, read_daily_report, get_performance]

    def run(self, message: str, stream: bool = False):
        """送出一則使用者訊息（同一個 session，保留前文）。"""
        return self.agent.run(message, session=self.session, stream=stream)

    async def close(self) -> None:
        for tool in self._mcp_tools:
            try:
                await tool.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 命令列：多輪對話（參考課堂範例 multi_turn_chat.py）
# ---------------------------------------------------------------------------

async def _chat_cli() -> int:
    from agents.llm import describe_model
    from agents.workflow import _console_confirm, _console_emit

    chat = ChatOrchestrator(emit=_console_emit, confirm=_console_confirm)
    print(f"台股模擬操盤系統（協調者模型：{describe_model('orchestrator')}）")
    print("輸入問題開始對話；直接按 Enter 或輸入 exit 離開。\n")
    try:
        while True:
            question = (await asyncio.to_thread(input, "你：")).strip()
            if not question or question.lower() in ("exit", "quit"):
                break
            stream = chat.run(question, stream=True)
            seen: set[str] = set()
            print("協調者：", end="", flush=True)
            async for update in stream:
                for c in update.contents:
                    if c.type == "function_call" and c.name and c.call_id not in seen:
                        seen.add(c.call_id)
                        print(f"\n[呼叫] {c.name}", flush=True)
                if update.text:
                    print(update.text, end="", flush=True)
            final = await stream.get_final_response()
            print(f"\n[token 用量] {json.dumps(final.usage_details, ensure_ascii=False)}\n")
    finally:
        await chat.close()
    return 0


def main() -> None:
    sys.exit(asyncio.run(_chat_cli()))


if __name__ == "__main__":
    main()
