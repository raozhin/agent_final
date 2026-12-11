"""介面層測試：格式化、Step 轉接、下單確認、模式切換（不啟動 Chainlit 伺服器）。"""

import os

import pytest

import config
from agents.workflow import TradingWorkflow
from tests.test_workflow import FakeAgents, make_svc
from ui import formatting as f
from ui.bridge import StepEmitter, agent_label, ask_confirmation

# ---------------------------------------------------------------------------
# 格式化
# ---------------------------------------------------------------------------

ACCT = {
    "ok": True, "initial_cash": 1_000_000, "cash": 960_845.0, "market_value": 39_100.0, "equity": 999_945.0,
    "realized_pnl": 0.0, "unrealized_pnl_net": -228.0, "total_return_pct": -0.01, "filled_orders": 1,
    "rejected_orders": 1,
    "positions": [{"symbol": "2884", "name": "玉山金", "shares": 1000, "avg_cost": 39.155, "price": 39.1,
                   "price_source": "mid_quote", "net": -228.0, "net_pct": -0.58}],
}


def test_account_panel():
    md = f.account_panel_md(ACCT)
    assert "999,945" in md and "960,845" in md and "-0.01%" in md
    assert "| 2884 | 玉山金 | 1,000 | 39.155 | 39.1* |" in md
    assert "非即時成交價" in md
    assert "目前沒有持股" in f.account_panel_md({**ACCT, "positions": []})
    assert "無法讀取" in f.account_panel_md({"ok": False, "error": "壞檔"})


def test_orders_table_newest_first():
    orders = [
        {"time": "t1", "side": "buy", "symbol": "2884", "name": "玉山金", "shares": 1000, "status": "filled",
         "fill": {"price": 39.1}, "reasons": {"risk_approval_id": "RA-1"}},
        {"time": "t2", "side": "buy", "symbol": "2884", "name": "玉山金", "shares": 1000, "status": "rejected",
         "reject_reason": "核准單號已使用", "fill": None, "reasons": {"risk_approval_id": "RA-1"}},
    ]
    md = f.orders_md(orders)
    assert md.index("t2") < md.index("t1")
    assert "拒單：核准單號已使用" in md and "RA-1" in md
    assert "尚無委託" in f.orders_md([])


def test_market_status_suggests_replay_when_closed_in_live():
    closed = {"ok": True, "is_open": False, "message": "今天是週末，台股休市。建議切換 replay 模式。"}
    assert "replay" in f.market_status_md(closed, "live")
    assert f.market_status_md(closed, "replay") == "🔴 今天是週末，台股休市。"
    assert "🟢" in f.market_status_md({"ok": True, "is_open": True, "message": "交易時段中。"}, "live")
    assert "無法取得" in f.market_status_md(None, "live")


def test_proposal_and_welcome():
    p = {"side": "buy", "symbol": "2884", "name": "玉山金", "shares": 2000, "price": 39.1,
         "price_source": "last_trade", "approval_id": "RA-x", "technical": "偏多", "news": "中性",
         "size_reason": "目標部位 10%"}
    md = f.proposal_md(p)
    assert "買進 2884 玉山金 2,000 股" in md and "78,200" in md and "RA-x" in md and "模擬交易" in md
    w = f.welcome_md("live", "Azure OpenAI / gpt-5-mini", False, None)
    assert "即時模式" in w and "自動模式" in w and "不連接任何真實券商" in w


def test_positions_risk():
    res = {"ok": True, "stop_loss_pct": 8.0, "take_profit_pct": 15.0, "positions": [
        {"symbol": "2884", "name": "玉山金", "shares": 1000, "avg_cost": 40, "price": 36, "pnl_pct": -10.0,
         "stop_loss_triggered": True, "take_profit_triggered": False}]}
    md = f.positions_risk_md(res)
    assert "觸發停損" in md and "-10.00%" in md and "停損線 -8.0%" in md


# ---------------------------------------------------------------------------
# Step 轉接
# ---------------------------------------------------------------------------

class FakeStep:
    created: list["FakeStep"] = []

    def __init__(self, name, type, parent_id=None, **kw):
        self.name, self.type, self.parent_id = name, type, parent_id
        self.id = f"id{len(FakeStep.created)}"
        self.output, self.is_error, self.sent, self.updates = "", False, False, 0
        FakeStep.created.append(self)

    async def send(self):
        self.sent = True

    async def stream_token(self, token):
        self.output += token

    async def update(self):
        self.updates += 1


@pytest.fixture
def steps():
    FakeStep.created = []
    return FakeStep.created


async def test_step_emitter_nesting_and_streaming(steps):
    em = StepEmitter(step_factory=FakeStep)
    await em("stage", "技術分析 ∥ 新聞情緒（平行執行）", {})
    await em("agent_start", "TechnicalAnalyst", {})
    await em("agent_start", "NewsSentimentAnalyst", {})
    await em("tool_call", "TechnicalAnalyst", {"tool": "get_indicators"})
    await em("agent_text", "TechnicalAnalyst", {"text": "偏"})
    await em("agent_text", "NewsSentimentAnalyst", {"text": "中性"})
    await em("agent_text", "TechnicalAnalyst", {"text": "多"})
    await em("agent_error", "NewsSentimentAnalyst", {"error": "逾時"})
    await em("stage", "協調者決策", {})
    await em("agent_start", "Orchestrator", {})
    await em("agent_done", "Orchestrator", {"text": "決策：hold"})
    await em("done", "流程結束", {})

    stage1, tech, news, stage2, orch = steps
    assert stage1.type == "run" and tech.parent_id == stage1.id and news.parent_id == stage1.id
    assert tech.name == agent_label("TechnicalAnalyst")
    assert "get_indicators" in tech.output and tech.output.endswith("偏多")
    assert news.is_error and "逾時" in news.output
    assert orch.parent_id == stage2.id and orch.output == "決策：hold"
    assert all(s.updates >= 1 for s in steps)     # 每個區塊都有收尾


async def test_step_emitter_with_real_workflow(tmp_path, steps):
    """真實流程（假 LLM）跑完後，每個階段都有對應的 Step。"""
    svc = make_svc(tmp_path)
    em = StepEmitter(step_factory=FakeStep)

    async def yes(_p):
        return True

    report = await TradingWorkflow(svc, FakeAgents(svc), require_confirmation=True).run("2884", emit=em, confirm=yes)
    assert report.outcome == "filled"
    names = [s.name for s in steps if s.type == "run"]
    assert names[:2] == ["持股巡檢", "技術分析 ∥ 新聞情緒（平行執行）"]
    assert "風控審核" in names and "等待人工確認" in names and "交易執行" in names
    assert any("委託提案" in s.output for s in steps if s.type == "run")
    assert em.stage_step is None and not em.agent_steps


# ---------------------------------------------------------------------------
# 下單確認
# ---------------------------------------------------------------------------

PROPOSAL = {"side": "buy", "symbol": "2884", "shares": 1000, "price": 39.1}


@pytest.mark.parametrize("answer, expected", [
    ({"payload": {"value": "confirm"}}, True),
    ({"payload": {"value": "cancel"}}, False),
    (None, False),                                   # 逾時
])
async def test_ask_confirmation(answer, expected):
    seen = {}

    async def ask(content, actions, timeout):
        seen["content"] = content
        return answer

    assert await ask_confirmation(PROPOSAL, ask=ask) is expected
    assert "確認模擬下單" in seen["content"]


# ---------------------------------------------------------------------------
# 模式切換
# ---------------------------------------------------------------------------

def test_set_mode(monkeypatch):
    monkeypatch.setattr(config.settings, "mode", "replay")
    monkeypatch.setenv("MODE", "replay")
    config.set_mode("live")
    assert config.settings.mode == "live" and os.environ["MODE"] == "live"
    with pytest.raises(ValueError):
        config.set_mode("real")


def test_replay_close_is_not_marked_as_estimate():
    from ui import formatting as f

    acct = {"ok": True, "equity": 1_000_000, "cash": 838_000, "market_value": 162_000, "unrealized_pnl_net": 0,
            "realized_pnl": 0, "total_return_pct": 0, "initial_cash": 1_000_000, "filled_orders": 1,
            "rejected_orders": 0,
            "positions": [{"symbol": "2412", "name": "中華電", "shares": 1000, "avg_cost": 162.2, "price": 162.0,
                           "price_source": "replay_close", "net": -200, "net_pct": -0.1}]}
    md = f.account_panel_md(acct)
    assert "162.0*" not in md and "推估" not in md
