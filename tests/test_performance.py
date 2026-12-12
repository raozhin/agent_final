"""試跑成績統計與對話查詢歷史紀錄的工具（不呼叫模型）。"""

import pandas as pd

from agents.autopilot import AutopilotStore, compute_performance
from agents.orchestrator import ChatOrchestrator
from tools import performance as pf


def order(side, symbol, realized=None, status="filled", mode="replay"):
    return {"side": side, "symbol": symbol, "status": status, "mode": mode,
            "fill": {"realized_pnl": realized} if status == "filled" else None,
            "reasons": {"technical": "多頭排列", "news": "偏多", "risk_approval_id": "r1"}}


ORDERS = [order("buy", "2408"), order("sell", "2408", 5000), order("buy", "2881"),
          order("sell", "2881", -2000), order("buy", "2330", status="rejected"), order("buy", "2412")]


def test_max_drawdown():
    assert pf.max_drawdown([100, 110, 99, 120, 108])["max_drawdown_pct"] == -10.0
    assert pf.max_drawdown([100, 101, 102])["max_drawdown_pct"] == 0.0
    assert pf.pct(100, 103) == 3.0 and pf.pct(0, 5) is None


def test_trade_stats():
    t = pf.trade_stats(ORDERS)
    assert (t["filled"], t["buys"], t["sells"], t["rejected"]) == (5, 3, 2, 1)
    assert t["win_rate_pct"] == 50.0 and t["avg_win"] == 5000 and t["avg_loss"] == -2000
    assert t["realized_pnl"] == 3000 and t["symbols_traded"] == ["2408", "2412", "2881"]
    assert pf.trade_stats([])["win_rate_pct"] is None


def test_summarize_with_benchmark():
    curve = [{"date": "2026-12-01", "equity": 1_000_000}, {"date": "2026-12-02", "equity": 1_020_000},
             {"date": "2026-12-03", "equity": 1_010_000}]
    acct = {"initial_cash": 1_000_000, "equity": 1_010_000, "total_return_pct": 1.0, "positions": []}
    log = [{"cost_usd": 0.1, "analyses": [{"outcome_label": "觀望"}, {"outcome_label": "已成交"}]},
           {"cost_usd": 0.05, "analyses": [{"outcome_label": "觀望"}], "exits": []}]
    s = pf.summarize(acct, curve, ORDERS, log, {"symbol": "0050", "start_close": 200, "end_close": 198})
    assert s["days"] == 3 and s["start_date"] == "2026-12-01"
    assert s["benchmark_return_pct"] == -1.0 and s["excess_return_pct"] == 2.0
    assert s["max_drawdown_pct"] == -0.98 and s["cost_usd"] == 0.15 and s["rounds"] == 2
    assert s["outcomes"] == {"觀望": 2, "已成交": 1}
    md = pf.summary_md(s, "replay")
    assert "| 總報酬率 | +1.00% |" in md and "| 同期 0050 報酬率 | -1.00% |" in md and "勝率" in md


class FakeStore:
    def __init__(self, orders):
        self.orders = orders

    def load(self):
        return {"orders": self.orders}


class FakeAccount:
    def __init__(self, orders=ORDERS):
        self.store = FakeStore(orders)

    async def get_account(self):
        return {"ok": True, "initial_cash": 1_000_000, "equity": 1_030_000, "cash": 500_000,
                "market_value": 530_000, "total_return_pct": 3.0, "positions": []}

    async def get_order_history(self, limit=20, symbol=None, status=None):
        rows = [o for o in self.store.orders if symbol is None or o["symbol"] == symbol]
        return {"ok": True, "orders": rows[-limit:][::-1]}


class FakeHistory:
    async def get_daily(self, symbol, period="6mo"):
        idx = pd.to_datetime(["2026-11-30", "2026-12-01", "2026-12-03"])
        return pd.DataFrame({"close": [190.0, 200.0, 210.0]}, index=idx), {}


async def test_equity_curve_and_compute_performance(tmp_path):
    store = AutopilotStore(tmp_path / "autopilot")
    acct = await FakeAccount().get_account()
    store.record_equity("replay", "2026-12-01", {**acct, "equity": 1_000_000})
    store.record_equity("replay", "2026-12-02", acct)
    store.record_equity("replay", "2026-12-02", {**acct, "equity": 1_030_000})   # 同一天重寫只留一筆
    store.record_equity("live", "2026-12-02", acct)
    assert [p["date"] for p in store.equity_curve("replay")] == ["2026-12-01", "2026-12-02"]

    s = await compute_performance(FakeAccount(), store, "replay", FakeHistory())
    # 0050：起日 12/01 收 200，訖日 12/02 沒有資料 → 用之前最近的 12/01（200）
    assert s["benchmark_return_pct"] == 0.0 and s["total_return_pct"] == 3.0 and s["days"] == 2
    assert s["trades"]["filled"] == 5


async def test_chat_history_tools(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "settings", config.settings.__class__(**{**config.settings.__dict__,
                                                                         "mode": "replay"}))
    store = AutopilotStore(tmp_path / "autopilot")
    folder = store.reports_dir("replay")
    folder.mkdir(parents=True)
    (folder / "2026-12-01.md").write_text("# 12/01 報告\n買進南亞科：記憶體族群強勢", encoding="utf-8")
    (folder / "summary.md").write_text("x", encoding="utf-8")
    trade, listing, read, perf = ChatOrchestrator._history_tools(FakeAccount(), store, FakeHistory())

    res = await trade(symbol="2408")
    assert [o["side"] for o in res["orders"]] == ["sell", "buy"] and res["orders"][0]["reasons"]["technical"]
    assert listing() == {"mode": "replay", "days": ["2026-12-01"]}
    assert "記憶體族群強勢" in read("2026-12-01")["content"]
    assert read("2026-12-09")["ok"] is False and read("../../.env")["ok"] is False   # 不能讀報告以外的檔案
    assert (await perf())["total_return_pct"] == 3.0
