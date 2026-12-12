"""多重 Agent 交易流程（由 Python 控制每一道關卡）。

流程：
    0. 持股巡檢：若該股已觸發停損 → 直接提出賣出（停損紀律由程式強制，不問 LLM）
    1. 技術分析 Agent ∥ 新聞情緒 Agent（asyncio.gather 平行執行，同課堂 parallel_pipeline 寫法）
    2. 協調者 Agent 綜合兩者，以結構化輸出決定 buy / sell / hold
    3. 程式護欄：沒持股不能賣；技術面無法判斷、有重大利空或持股虧損中（攤平）不買
    4. 程式計算下單股數（目標部位與風控上限）
    5. 風控 Agent 審核 → 否決就停止（核心規則 3）
    6. 人工確認（Chainlit 按鈕；config 可關閉）→ 取消就停止（核心規則 4）
    7. 交易執行 Agent 憑核准單號下單，並記錄理由（核心規則 2）

LLM 只負責「解讀與決策」，任何一道關卡要不要放行都是程式判斷。
emit 回呼讓介面即時顯示每個 Agent 的串流輸出；confirm 回呼讓介面顯示確認按鈕。

單獨執行：
    python -m agents.workflow 2884
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

from agent_framework import Agent, AgentResponse

from agents import news_sentiment, risk_manager, technical_analyst, trade_executor
from agents.orchestrator import TradeDecision, build_decision_prompt, create_decision_agent
from agents.news_cache import get_news_cache
from agents.usage import BudgetExceededError, budget_message, get_ledger

logger = logging.getLogger(__name__)

# emit(stage, agent_or_title, data)：stage 例如 "stage"、"agent_text"、"tool_call"、"agent_done"
EmitFn = Callable[[str, str, dict], Awaitable[None]]
# confirm(proposal) → True 表示使用者同意下單
ConfirmFn = Callable[[dict], Awaitable[bool]]


async def _noop_emit(stage: str, who: str, data: dict) -> None:
    return None


# ---------------------------------------------------------------------------
# 結果
# ---------------------------------------------------------------------------

OUTCOME_LABELS = {
    "hold": "觀望（不下單）",
    "vetoed": "風控否決",
    "cancelled": "使用者取消",
    "filled": "已成交",
    "rejected": "下單被拒",
    "not_executed": "未下單",
    "error": "流程錯誤",
    "budget": "預算已用完（未分析）",
}


@dataclass
class WorkflowReport:
    symbol: str
    name: str | None = None
    position_note: str | None = None
    technical_text: str = ""
    technical_verdict: str = "無法判斷"
    news_text: str = ""
    news_verdict: str = "無法判斷"
    news_major_risk: bool = False
    decision: dict | None = None          # 協調者的結構化決策
    guardrail_notes: list[str] = field(default_factory=list)
    proposal: dict | None = None          # 程式產生的委託提案（方向、股數、價格）
    risk_text: str = ""
    risk_approved: bool | None = None
    approval_id: str | None = None
    confirmed: bool | None = None
    execution_text: str = ""
    execution_status: str | None = None
    outcome: str = "hold"
    usage: dict[str, dict] = field(default_factory=dict)
    news_cached: bool = False             # 新聞面是否沿用今日快取
    exit_reason: str | None = None        # 自動出場原因（停損／停利）

    @property
    def outcome_label(self) -> str:
        return OUTCOME_LABELS.get(self.outcome, self.outcome)

    def total_tokens(self) -> int:
        return sum(int(u.get("total_token_count") or 0) for u in self.usage.values())

    def cost_usd(self) -> float:
        """本次流程的估算花費（依 config 的價格）。"""
        from agents.usage import get_ledger
        from tools.cost import estimate_cost, usage_from_details

        prices = get_ledger().prices
        return round(sum(estimate_cost(usage_from_details(u), prices) for u in self.usage.values()), 6)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["outcome_label"] = self.outcome_label
        d["total_tokens"] = self.total_tokens()
        d["cost_usd"] = self.cost_usd()
        return d

    def summary_markdown(self) -> str:
        """給使用者看的精簡摘要（數字皆取自程式結果）。"""
        lines = [f"## {self.symbol} {self.name or ''} 分析結果：**{self.outcome_label}**"]
        if self.position_note:
            lines.append(f"- 持股狀態：{self.position_note}")
        lines.append(f"- 技術面：{self.technical_verdict}")
        news = self.news_verdict + ("（有重大利空）" if self.news_major_risk else "")
        lines.append(f"- 新聞面：{news}")
        if self.decision:
            lines.append(f"- 協調者決策：{self.decision['action']}（信心：{self.decision['confidence']}）"
                         f"—— {self.decision['rationale']}")
        for note in self.guardrail_notes:
            lines.append(f"- 程式護欄：{note}")
        if self.proposal:
            p = self.proposal
            lines.append(f"- 委託提案：{'買進' if p['side'] == 'buy' else '賣出'} {p['shares']} 股，"
                         f"參考價 {p['price']}（{p.get('size_reason', '')}）")
        if self.risk_approved is not None:
            lines.append(f"- 風控：{'核准 ' + (self.approval_id or '') if self.risk_approved else '否決'}")
        if self.confirmed is not None:
            lines.append(f"- 人工確認：{'同意' if self.confirmed else '取消'}")
        if self.execution_status:
            lines.append(f"- 執行結果：{self.execution_status}")
        lines.append(f"- 本次 token 用量：{self.total_tokens():,}（估算約 ${self.cost_usd():.4f}，不含網路搜尋費）")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent 來源（測試時可替換成假 LLM）
# ---------------------------------------------------------------------------

class AgentSet:
    """建立流程用到的 Agent。預設使用設定檔的模型與自建 MCP Server。"""

    def __init__(self):
        self._tools: list[Any] = []

    def _track(self, tool):
        self._tools.append(tool)
        return tool

    def technical(self) -> Agent:
        from agents.mcp_tools import twstock_data_tool

        tool = self._track(twstock_data_tool(["get_indicators", "get_quote", "get_kline", "market_status"]))
        return technical_analyst.create_technical_agent(tools=[tool])

    def news(self, as_of=None) -> Agent:
        return news_sentiment.create_news_agent(as_of=as_of)

    def decision(self) -> Agent:
        return create_decision_agent()

    def risk(self) -> Agent:
        from agents.mcp_tools import paper_account_tool

        return risk_manager.create_risk_agent(tools=[self._track(paper_account_tool(risk_manager.RISK_TOOLS))])

    def executor(self) -> Agent:
        from agents.mcp_tools import paper_account_tool

        tool = self._track(paper_account_tool(trade_executor.EXECUTOR_TOOLS))
        return trade_executor.create_executor_agent(tools=[tool])

    async def close(self) -> None:
        """關閉這次流程開啟的 MCP 子行程。"""
        for tool in self._tools:
            try:
                await tool.close()
            except Exception:  # 關閉失敗不影響結果
                logger.debug("關閉 MCP 工具失敗", exc_info=True)
        self._tools.clear()


# ---------------------------------------------------------------------------
# 流程
# ---------------------------------------------------------------------------

class TradingWorkflow:
    def __init__(
        self,
        account,                         # PaperAccountService（程式端：持股、股數計算）
        agents: AgentSet | None = None,
        require_confirmation: bool | None = None,
    ):
        from config import settings

        self.account = account
        self.agents = agents or AgentSet()
        self.require_confirmation = (
            settings.require_order_confirmation if require_confirmation is None else require_confirmation
        )

    def replay_date(self):
        """回放模式時回傳回放日（date），即時模式回傳 None。"""
        fn = getattr(getattr(self.account, "prices", None), "replay_date", None)
        try:
            return fn() if callable(fn) else None
        except Exception:   # 回放資料有問題時，新聞照常搜尋，不讓流程中斷
            logger.warning("讀取回放日失敗", exc_info=True)
            return None

    @classmethod
    def default(cls) -> "TradingWorkflow":
        from mcp_servers.paper_account.server import PaperAccountService

        return cls(PaperAccountService.default())

    async def _run_agent(self, name: str, agent: Agent, prompt: str, emit: EmitFn,
                         report: WorkflowReport) -> AgentResponse | None:
        """串流執行一個 Agent，把文字與工具呼叫即時轉給介面；失敗回傳 None（不讓流程崩潰）。"""
        await emit("agent_start", name, {})
        try:
            stream = agent.run(prompt, stream=True)
            seen: set[str] = set()
            async for update in stream:
                for c in update.contents:
                    if c.type == "function_call" and c.name and c.call_id not in seen:
                        seen.add(c.call_id)
                        await emit("tool_call", name, {"tool": c.name})
                if update.text:
                    await emit("agent_text", name, {"text": update.text})
            final = await stream.get_final_response()
        except BudgetExceededError as exc:
            report.guardrail_notes.append(str(exc))
            await emit("agent_error", name, {"error": str(exc)})
            return None
        except Exception as exc:
            logger.exception("%s 執行失敗", name)
            await emit("agent_error", name, {"error": f"{type(exc).__name__}: {exc}"})
            return None
        report.usage[name] = dict(final.usage_details or {})
        await emit("agent_done", name, {"text": final.text})
        return final

    async def run(self, symbol: str, user_note: str | None = None,
                  emit: EmitFn | None = None, confirm: ConfirmFn | None = None,
                  exit_on_take_profit: bool = False) -> WorkflowReport:
        """exit_on_take_profit：自動模式用，觸發停利時也由程式直接提出賣出（手動分析時交給協調者判斷）。"""
        emit = emit or _noop_emit
        report = None
        try:
            report = await self._run(symbol, user_note, emit, confirm, exit_on_take_profit)
            return report
        finally:
            await self.agents.close()
            # 通知介面流程結束（關閉尚未結束的顯示區塊）
            await emit("done", "流程結束", {"outcome": report.outcome if report else "error"})

    async def _run(self, symbol: str, user_note: str | None, emit: EmitFn,
                   confirm: ConfirmFn | None, exit_on_take_profit: bool = False) -> WorkflowReport:
        from mcp_servers.twstock_data.realtime import normalize_symbol

        report = WorkflowReport(symbol=normalize_symbol(symbol))
        code = report.symbol

        # 預算已用完：不啟動任何 Agent
        ledger = get_ledger()
        if ledger.exceeded():
            report.guardrail_notes.append(budget_message(ledger))
            report.outcome = "budget"
            return report

        # ---- 0. 持股巡檢（停損紀律由程式強制） ----
        await emit("stage", "持股巡檢", {})
        positions = await self.account.check_positions_risk()
        held = next((p for p in positions.get("positions", []) if p["symbol"] == code), None)
        if held:
            report.name = held.get("name")
            report.position_note = f"持有 {held['shares']} 股，均價 {held['avg_cost']}，損益 {held['pnl_pct']}%"
        if report.name is None:
            report.name = await self.account.lookup_name(code)
        if held and held["stop_loss_triggered"]:
            report.exit_reason = "停損"
            report.guardrail_notes.append(f"持股虧損 {held['pnl_pct']}%，已觸發停損，程式直接提出賣出")
            report.decision = {"action": "sell", "confidence": "高",
                               "rationale": "觸發停損，依紀律賣出（程式判定，未詢問 LLM）"}
            report.technical_text = f"觸發停損（虧損 {held['pnl_pct']}%），依停損紀律出場"
            report.news_text = "停損紀律優先，不依新聞面判斷"
            return await self._propose_and_execute(report, "sell", emit, confirm)
        if held and exit_on_take_profit and held["take_profit_triggered"]:
            report.exit_reason = "停利"
            report.guardrail_notes.append(f"持股獲利 {held['pnl_pct']}%，已觸發停利，自動模式由程式直接提出賣出")
            report.decision = {"action": "sell", "confidence": "高",
                               "rationale": "觸發停利，自動模式依紀律獲利了結（程式判定，未詢問 LLM）"}
            report.technical_text = f"觸發停利（獲利 {held['pnl_pct']}%），依停利紀律出場"
            report.news_text = "停利紀律優先，不依新聞面判斷"
            return await self._propose_and_execute(report, "sell", emit, confirm)

        # ---- 1. 技術面 ∥ 新聞面（平行） ----
        await emit("stage", "技術分析 ∥ 新聞情緒（平行執行）", {})
        tech_prompt = technical_analyst.build_prompt(code, user_note)
        as_of = self.replay_date()
        news_cache = get_news_cache()
        cached_news = news_cache.get(code, as_of)
        tech_task = self._run_agent(technical_analyst.NAME, self.agents.technical(), tech_prompt, emit, report)
        if cached_news:
            # 今天已分析過這檔的新聞：直接沿用，不再網路搜尋（省費用）
            await emit("agent_done", news_sentiment.NAME, {"text": "（沿用今日新聞分析快取）\n" + cached_news})
            tech_res, news_text = await tech_task, cached_news
        else:
            news_prompt = news_sentiment.build_prompt(code, report.name, as_of)
            tech_res, news_res = await asyncio.gather(
                tech_task, self._run_agent(news_sentiment.NAME, self.agents.news(as_of), news_prompt, emit, report))
            news_text = news_res.text if news_res else ""
        report.technical_text = (tech_res.text if tech_res else "") or technical_analyst.INCOMPLETE_MESSAGE
        report.news_text = news_text or news_sentiment.INCOMPLETE_MESSAGE
        report.news_cached = bool(cached_news)
        report.technical_verdict = technical_analyst.parse_verdict(report.technical_text).verdict
        nv = news_sentiment.parse_news_verdict(report.news_text)
        report.news_verdict, report.news_major_risk = nv.verdict, nv.major_risk
        if not cached_news and nv.verdict != "無法判斷":
            news_cache.put(code, report.news_text, as_of)

        # ---- 2. 協調者決策（結構化輸出） ----
        await emit("stage", "協調者決策", {})
        decision = await self._decide(report, user_note, emit)
        if decision is None:
            report.guardrail_notes.append("協調者未產生有效決策，視為觀望")
            report.outcome = "hold"
            return report
        report.decision = decision.model_dump()

        # ---- 3. 程式護欄 ----
        action = decision.action
        if action == "sell" and not held:
            report.guardrail_notes.append("協調者建議賣出，但目前沒有持股，改為觀望")
            action = "hold"
        if action == "buy" and report.technical_verdict == "無法判斷":
            report.guardrail_notes.append("技術面無法判斷，不買進")
            action = "hold"
        if action == "buy" and report.news_major_risk:
            report.guardrail_notes.append("新聞面有重大利空，不買進")
            action = "hold"
        if action == "buy" and held and (held.get("pnl_pct") or 0) < 0:
            report.guardrail_notes.append(f"持股虧損 {held['pnl_pct']}%，不攤平（只加碼獲利中的部位）")
            action = "hold"
        if action == "hold":
            report.outcome = "hold"
            return report
        return await self._propose_and_execute(report, action, emit, confirm)

    async def _decide(self, report: WorkflowReport, user_note: str | None, emit: EmitFn) -> TradeDecision | None:
        name = "Orchestrator"
        await emit("agent_start", name, {})
        try:
            agent = self.agents.decision()
            prompt = build_decision_prompt(report.symbol, report.name, report.position_note,
                                           report.technical_text, report.news_text, user_note)
            result = await agent.run(prompt, options={"response_format": TradeDecision})
            report.usage[name] = dict(result.usage_details or {})
            decision = result.value if isinstance(result.value, TradeDecision) else \
                TradeDecision.model_validate_json(result.text)
        except BudgetExceededError as exc:
            report.guardrail_notes.append(str(exc))
            await emit("agent_error", name, {"error": str(exc)})
            return None
        except Exception as exc:
            logger.exception("協調者決策失敗")
            await emit("agent_error", name, {"error": f"{type(exc).__name__}: {exc}"})
            return None
        await emit("agent_done", name, {"text": f"決策：{decision.action}（信心：{decision.confidence}）\n{decision.rationale}",
                                        "decision": decision.model_dump()})
        return decision

    async def _propose_and_execute(self, report: WorkflowReport, side: str, emit: EmitFn,
                                   confirm: ConfirmFn | None) -> WorkflowReport:
        code = report.symbol
        # ---- 4. 程式計算股數 ----
        await emit("stage", "計算下單股數", {})
        size = await self.account.suggest_order_size(code, side)
        if not size.get("ok"):
            report.guardrail_notes.append(f"無法計算股數：{size.get('error')}")
            report.outcome = "not_executed"
            return report
        report.name = report.name or size.get("name")
        if size["shares"] <= 0:
            report.guardrail_notes.append(size["reason"])
            report.outcome = "hold"
            return report
        report.proposal = {"side": side, "shares": size["shares"], "price": size["price"],
                           "price_source": size["price_source"], "size_reason": size["reason"]}
        await emit("proposal", "委託提案", report.proposal)

        tech_summary = _short(report.technical_text)
        news_summary = _short(report.news_text)

        # ---- 5. 風控審核 ----
        await emit("stage", "風控審核", {})
        risk_res = await self._run_agent(
            risk_manager.NAME, self.agents.risk(),
            risk_manager.build_prompt(code, side, size["shares"], tech_summary, news_summary), emit, report)
        report.risk_text = (risk_res.text if risk_res else "") or risk_manager.INCOMPLETE_MESSAGE
        decision = risk_manager.parse_risk_decision(report.risk_text)
        report.risk_approved, report.approval_id = decision.approved, decision.approval_id
        if not decision.approved:
            report.outcome = "vetoed"
            return report
        shares = min(size["shares"], decision.shares or size["shares"])
        report.proposal["shares"] = shares

        # ---- 6. 人工確認 ----
        if self.require_confirmation:
            if confirm is None:
                report.guardrail_notes.append("設定要求人工確認，但沒有提供確認介面，未下單")
                report.outcome = "not_executed"
                return report
            await emit("stage", "等待人工確認", report.proposal)
            report.confirmed = bool(await confirm({**report.proposal, "symbol": code, "name": report.name,
                                                   "approval_id": decision.approval_id,
                                                   "technical": report.technical_verdict,
                                                   "news": report.news_verdict}))
            if not report.confirmed:
                report.outcome = "cancelled"
                return report

        # ---- 7. 交易執行 ----
        await emit("stage", "交易執行", {})
        exec_res = await self._run_agent(
            trade_executor.NAME, self.agents.executor(),
            trade_executor.build_prompt(code, side, shares, decision.approval_id, tech_summary, news_summary),
            emit, report)
        report.execution_text = (exec_res.text if exec_res else "") or trade_executor.INCOMPLETE_MESSAGE
        report.execution_status = trade_executor.parse_execution(report.execution_text).status
        report.outcome = {"成交": "filled", "拒單": "rejected"}.get(report.execution_status, "not_executed")
        return report


def _short(text: str, limit: int = 300) -> str:
    """把 Agent 長篇輸出截成摘要，傳給下一個 Agent（節省 token）。"""
    text = (text or "").strip()
    # 優先保留結論段落
    for key in ("技術面結論", "新聞面結論"):
        idx = text.find(key)
        if idx != -1:
            return text[max(0, idx - 150): idx + 150].strip()
    return text[:limit]


# ---------------------------------------------------------------------------
# 命令列
# ---------------------------------------------------------------------------

async def _console_emit(stage: str, who: str, data: dict) -> None:
    if stage == "stage":
        print(f"\n\n======== {who} ========", flush=True)
    elif stage == "agent_start":
        print(f"\n--- [{who}] ---", flush=True)
    elif stage == "tool_call":
        print(f"\n[{who} 呼叫工具] {data['tool']}", flush=True)
    elif stage == "agent_text":
        print(data["text"], end="", flush=True)
    elif stage == "agent_done" and "decision" in data:
        print(data["text"], flush=True)
    elif stage == "agent_error":
        print(f"\n[{who} 錯誤] {data['error']}", flush=True)
    elif stage == "proposal":
        print(f"\n委託提案：{json.dumps(data, ensure_ascii=False)}", flush=True)


async def _console_confirm(proposal: dict) -> bool:
    action = "買進" if proposal["side"] == "buy" else "賣出"
    question = (f"\n>>> 確認模擬下單：{action} {proposal['symbol']} {proposal.get('name') or ''} "
                f"{proposal['shares']} 股（參考價 {proposal['price']}）？[y/N] ")
    answer = await asyncio.to_thread(input, question)
    return answer.strip().lower() in ("y", "yes")


async def _run_cli(symbol: str, note: str | None) -> int:
    wf = TradingWorkflow.default()
    report = await wf.run(symbol, note, emit=_console_emit, confirm=_console_confirm)
    print("\n\n" + report.summary_markdown())
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="多重 Agent 交易流程（開發測試用）")
    parser.add_argument("symbol")
    parser.add_argument("--note", default=None, help="使用者補充說明")
    args = parser.parse_args()
    sys.exit(asyncio.run(_run_cli(args.symbol, args.note)))


if __name__ == "__main__":
    main()
