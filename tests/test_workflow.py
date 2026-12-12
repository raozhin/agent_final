"""多重 Agent 交易流程與協調者的單元測試。

所有 LLM 都是照劇本回覆的假 client；模擬帳戶使用真的程式邏輯（暫存資料夾），
因此風控核准單號、股數計算、下單成交都是真實流程。
"""

import json
import re

import pytest
from agent_framework import Agent

from agents import news_sentiment, risk_manager, technical_analyst, trade_executor
from agents.orchestrator import ChatOrchestrator, TradeDecision, build_decision_prompt
from agents.workflow import TradingWorkflow, WorkflowReport, _short
from mcp_servers.paper_account import account as acc
from mcp_servers.paper_account.server import PaperAccountService
from mcp_servers.paper_account.store import AccountStore
from tests.fakes import ScriptedChatClient, reply, tool_call
from tests.test_paper_account import Clock, FakePrices
from tools.risk_rules import RiskRules, suggest_order_shares

TECH_BULL = "### 2884 技術面\n**技術面結論：偏多**（信心：中）\n理由：站上月線。"
TECH_BEAR = "**技術面結論：偏空**（信心：中）"
NEWS_NEUTRAL = "- 重大利空：無\n**新聞面結論：中性**（信心：中）"
NEWS_MAJOR = "- 重大利空：有（遭裁罰）\n**新聞面結論：負面**（信心：高）"


def decision_json(action, confidence="中"):
    return json.dumps({"action": action, "confidence": confidence, "rationale": "技術面與新聞面綜合判斷"},
                      ensure_ascii=False)


# ---------------------------------------------------------------------------
# 假的 Agent 組合：風控與交易執行會呼叫「真的」模擬帳戶邏輯
# ---------------------------------------------------------------------------

class FakeAgents:
    def __init__(self, svc, tech=TECH_BULL, news=NEWS_NEUTRAL, action="buy", risk_ok=True,
                 tech_error=False):
        self.svc = svc
        self.tech, self.news_text, self.action, self.risk_ok, self.tech_error = tech, news, action, risk_ok, tech_error
        self.created: list[str] = []
        self.closed = False

    def _latest_approval(self):
        approvals = self.svc.store.load()["risk_approvals"]
        return approvals[-1] if approvals else None

    def technical(self):
        self.created.append("technical")
        if self.tech_error:
            class Boom(ScriptedChatClient):
                def _inner_get_response(self, **kw):
                    raise RuntimeError("模型連線失敗")
            return Agent(client=Boom([]), name="t")
        return Agent(client=ScriptedChatClient([reply(self.tech)]), name="t")

    def news(self, as_of=None):
        self.created.append("news")
        return Agent(client=ScriptedChatClient([reply(self.news_text)]), name="n")

    def decision(self):
        self.created.append("decision")
        return Agent(client=ScriptedChatClient([reply(decision_json(self.action))]), name="d")

    def risk(self):
        self.created.append("risk")
        svc = self.svc

        async def check_order_risk(symbol: str, side: str, shares: int) -> dict:
            """風控檢查"""
            return await svc.check_order_risk(symbol, side, shares)

        def answer(_messages):
            a = self._latest_approval()
            if self.risk_ok and a:
                return reply(f"**風控結論：核准**\n核准單號：{a['id']}\n核准股數：{a['shares']}")
            return reply("**風控結論：否決**\n理由：質性否決")

        def call(messages):
            # 從流程送來的提示詞讀出程式算好的股數（「…，2000 股。」）
            prompt = " ".join(m.text for m in messages)
            shares = int(re.search(r"(\d+) 股", prompt).group(1))
            side = re.search(r"side=(buy|sell)", prompt).group(1)     # 和真的風控 Agent 一樣從提示詞讀方向
            symbol = re.search(r"台股 (\w+)", prompt).group(1)
            return tool_call("check_order_risk", symbol=symbol, side=side, shares=shares)

        return Agent(client=ScriptedChatClient([call, answer]), tools=[check_order_risk], name="r")

    def executor(self):
        self.created.append("executor")
        svc = self.svc

        async def place_order(symbol: str, side: str, shares: int, technical_reason: str, news_reason: str,
                              risk_approval_id: str) -> dict:
            """模擬下單"""
            return await svc.place_order(symbol, side, shares, technical_reason, news_reason, risk_approval_id)

        def call(_messages):
            a = self._latest_approval()
            return tool_call("place_order", symbol=a["symbol"], side=a["side"], shares=a["shares"],
                             technical_reason="偏多", news_reason="中性", risk_approval_id=a["id"])

        def answer(_messages):
            last = svc.store.load()["orders"][-1]
            return reply("**執行結果：成交**" if last["status"] == "filled" else "**執行結果：拒單**")

        return Agent(client=ScriptedChatClient([call, answer]), tools=[place_order], name="e")

    async def close(self):
        self.closed = True


def make_svc(tmp_path, prices=None):
    store = AccountStore(tmp_path / "account.json", 1_000_000)
    return PaperAccountService(store, prices or FakePrices({"2884": 39.1}), acc.AccountRules(), now=Clock())


class Recorder:
    def __init__(self, answer=True):
        self.events = []
        self.proposals = []
        self.answer = answer

    async def emit(self, stage, who, data):
        self.events.append((stage, who))

    async def confirm(self, proposal):
        self.proposals.append(proposal)
        return self.answer


async def run(tmp_path, svc=None, agents=None, confirm_answer=True, require_confirmation=True, **agent_kw):
    svc = svc or make_svc(tmp_path)
    agents = agents or FakeAgents(svc, **agent_kw)
    rec = Recorder(confirm_answer)
    wf = TradingWorkflow(svc, agents, require_confirmation=require_confirmation)
    report = await wf.run("2884", emit=rec.emit, confirm=rec.confirm)
    return report, svc, agents, rec


# ---------------------------------------------------------------------------
# 流程
# ---------------------------------------------------------------------------

async def test_full_buy_flow_filled(tmp_path):
    report, svc, agents, rec = await run(tmp_path)
    assert report.outcome == "filled" and report.execution_status == "成交"
    assert report.technical_verdict == "偏多" and report.news_verdict == "中性"
    assert report.decision["action"] == "buy"
    # 程式計算股數：總資產 10% = 10 萬 ÷ 39.1 元 = 2557 股 → 取整張 2000 股
    assert report.proposal["shares"] == 2000
    assert svc.store.load()["positions"]["2884"]["shares"] == report.proposal["shares"]
    assert rec.proposals and rec.proposals[0]["approval_id"].startswith("RA-")
    assert agents.created == ["technical", "news", "decision", "risk", "executor"]
    assert agents.closed  # MCP 連線有關閉
    assert set(report.usage) >= {technical_analyst.NAME, news_sentiment.NAME, "Orchestrator",
                                 risk_manager.NAME, trade_executor.NAME}
    assert report.total_tokens() > 0
    assert ("stage", "技術分析 ∥ 新聞情緒（平行執行）") in rec.events


async def test_user_cancels(tmp_path):
    report, svc, agents, _ = await run(tmp_path, confirm_answer=False)
    assert report.outcome == "cancelled" and report.confirmed is False
    assert "executor" not in agents.created
    assert svc.store.load()["positions"] == {}


async def test_confirmation_required_but_no_ui(tmp_path):
    svc = make_svc(tmp_path)
    agents = FakeAgents(svc)
    report = await TradingWorkflow(svc, agents, require_confirmation=True).run("2884")
    assert report.outcome == "not_executed" and "executor" not in agents.created


async def test_auto_mode_without_confirmation(tmp_path):
    report, _, _, rec = await run(tmp_path, require_confirmation=False)
    assert report.outcome == "filled" and rec.proposals == [] and report.confirmed is None


async def test_hold_stops_before_risk(tmp_path):
    report, _, agents, _ = await run(tmp_path, action="hold")
    assert report.outcome == "hold" and "risk" not in agents.created


async def test_sell_without_position_becomes_hold(tmp_path):
    report, _, agents, _ = await run(tmp_path, action="sell", tech=TECH_BEAR)
    assert report.outcome == "hold" and any("沒有持股" in n for n in report.guardrail_notes)
    assert "risk" not in agents.created


async def test_major_news_risk_blocks_buy(tmp_path):
    report, _, agents, _ = await run(tmp_path, news=NEWS_MAJOR, action="buy")
    assert report.outcome == "hold" and report.news_major_risk
    assert any("重大利空" in n for n in report.guardrail_notes)


async def test_risk_veto_stops_flow(tmp_path):
    report, svc, agents, rec = await run(tmp_path, risk_ok=False)
    assert report.outcome == "vetoed" and report.risk_approved is False
    assert rec.proposals == [] and "executor" not in agents.created
    assert svc.store.load()["positions"] == {}


async def test_agent_failure_does_not_crash(tmp_path):
    report, _, _, rec = await run(tmp_path, tech_error=True, action="buy")
    assert report.technical_verdict == "無法判斷"
    assert report.outcome == "hold" and any("技術面無法判斷" in n for n in report.guardrail_notes)
    assert ("agent_error", technical_analyst.NAME) in rec.events


async def test_stock_too_expensive_gives_zero_shares(tmp_path):
    svc = make_svc(tmp_path, FakePrices({"2884": 2010.0}))  # 一張 201 萬 > 20% 上限
    report, _, agents, _ = await run(tmp_path, svc=svc)
    assert report.outcome == "hold" and "risk" not in agents.created
    assert any("風控上限內無法再買" in n for n in report.guardrail_notes)


async def test_stop_loss_forces_sell_without_llm_analysis(tmp_path):
    prices = FakePrices({"2884": 40.0})
    svc = make_svc(tmp_path, prices)
    aid = (await svc.check_order_risk("2884", "buy", 1000))["approval_id"]
    await svc.place_order("2884", "buy", 1000, "x", "x", aid)
    prices.prices["2884"] = 36.0                       # 均價約 40.057 → -10.1%，觸發停損
    agents = FakeAgents(svc, action="sell")
    report, _, _, _ = await run(tmp_path, svc=svc, agents=agents)
    assert report.decision["action"] == "sell" and "停損" in report.guardrail_notes[0]
    assert "technical" not in agents.created and "decision" not in agents.created
    assert report.outcome == "filled" and "2884" not in svc.store.load()["positions"]


# ---------------------------------------------------------------------------
# 決策與輔助函數
# ---------------------------------------------------------------------------

def test_decision_prompt_contains_reports():
    p = build_decision_prompt("2884", "玉山金", None, TECH_BULL, NEWS_NEUTRAL, "長期持有")
    assert "未持有" in p and "技術面結論" in p and "新聞面結論" in p and "長期持有" in p


def test_trade_decision_schema():
    d = TradeDecision.model_validate_json(decision_json("buy", "高"))
    assert d.action == "buy"
    with pytest.raises(Exception):
        TradeDecision.model_validate_json('{"action": "all_in", "confidence": "高", "rationale": "x"}')


def test_short_keeps_conclusion():
    long_text = "x" * 1000 + "\n**技術面結論：偏多**（信心：中）"
    assert "技術面結論：偏多" in _short(long_text)
    assert len(_short("a" * 1000)) == 300


def test_report_summary():
    r = WorkflowReport(symbol="2884", name="玉山金", outcome="vetoed", risk_approved=False,
                       usage={"a": {"total_token_count": 100}, "b": {"total_token_count": 50}})
    md = r.summary_markdown()
    assert "風控否決" in md and "150" in md
    assert r.to_dict()["outcome_label"] == "風控否決"


# ---------------------------------------------------------------------------
# 股數計算（程式決定，非 LLM）
# ---------------------------------------------------------------------------

def summary(cash=1_000_000, positions=()):
    positions = list(positions)
    mv = sum(p["shares"] * p["price"] for p in positions)
    return {"cash": cash, "market_value": mv, "equity": cash + mv, "positions": positions}


def test_suggest_buy_target_position():
    r = suggest_order_shares(summary(), "2884", "buy", 39.1, RiskRules(), 0.10)
    assert r["shares"] == 2000  # 10 萬 ÷ 39.1 = 2557 股 → 2 張


def test_suggest_buy_one_lot_when_target_too_small():
    # 目標 10 萬，一張 15 萬 → 目標不足一張，但 20% 上限允許 → 買一張
    assert suggest_order_shares(summary(), "2330", "buy", 150, RiskRules(), 0.10)["shares"] == 1000


def test_suggest_buy_blocked_by_limit():
    r = suggest_order_shares(summary(), "2330", "buy", 2010, RiskRules(), 0.10)
    assert r["shares"] == 0 and "無法再買" in r["reason"]


def test_suggest_sell_all():
    s = summary(cash=900_000, positions=[{"symbol": "2884", "shares": 3000, "price": 40, "avg_cost": 39}])
    assert suggest_order_shares(s, "2884", "sell", 40, RiskRules())["shares"] == 3000
    assert suggest_order_shares(summary(), "2884", "sell", 40, RiskRules())["shares"] == 0


# ---------------------------------------------------------------------------
# 多輪對話協調者
# ---------------------------------------------------------------------------

async def test_chat_orchestrator_runs_workflow_tool_and_keeps_history(tmp_path):
    svc = make_svc(tmp_path)
    agents = FakeAgents(svc)
    rec = Recorder()
    wf = TradingWorkflow(svc, agents, require_confirmation=True)
    client = ScriptedChatClient([
        tool_call("run_trading_workflow", symbol="2884"),
        reply("已完成，結果為已成交。"),
        reply("您剛才買了 2884。"),
    ])
    chat = ChatOrchestrator(workflow=wf, emit=rec.emit, confirm=rec.confirm, client=client,
                            technical_agent=Agent(client=ScriptedChatClient([]), name="t"),
                            news_agent=Agent(client=ScriptedChatClient([]), name="n"))
    r1 = await chat.run("幫我操作 2884")
    assert "已成交" in r1.text and chat.last_report.outcome == "filled"

    await chat.run("我剛剛買了什麼？")
    # 第二輪送給模型的訊息要包含第一輪的對話（多輪對話）
    second = [m.text for m in client.requests[-1]]
    assert any("幫我操作 2884" in t for t in second)
    tool_names = {t.name for t in chat.agent.default_options["tools"]}
    assert {"TechnicalAnalysis", "NewsSentiment", "run_trading_workflow"} <= tool_names
    assert "place_order" not in tool_names  # 協調者不能直接下單
    await chat.close()


async def test_add_to_winning_position_but_never_average_down(tmp_path):
    prices = FakePrices({"2884": 39.1})
    svc = make_svc(tmp_path, prices)
    first, *_ = await run(tmp_path, svc=svc, require_confirmation=False)
    held = svc.store.load()["positions"]["2884"]["shares"]
    assert first.outcome == "filled"

    prices.prices["2884"] = 41.0                                       # 獲利中 → 可加碼
    add, *_ = await run(tmp_path, svc=svc, require_confirmation=False)
    assert add.outcome == "filled" and svc.store.load()["positions"]["2884"]["shares"] > held

    prices.prices["2884"] = 37.0                                       # 虧損中 → 程式擋下攤平
    down, *_ = await run(tmp_path, svc=svc, require_confirmation=False)
    assert down.outcome == "hold" and any("不攤平" in n for n in down.guardrail_notes)
