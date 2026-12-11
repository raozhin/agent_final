"""模擬帳戶 MCP Server 單元測試：報價以假資料取代，帳戶檔寫在 pytest 的暫存資料夾。"""

import json
from datetime import datetime, timedelta

import pytest
from fastmcp import Client

from mcp_servers.paper_account import account as acc
from mcp_servers.paper_account.server import PaperAccountService, create_server
from mcp_servers.paper_account.store import AccountStore, AccountStoreError, new_state
from mcp_servers.twstock_data.market_hours import TPE
from mcp_servers.twstock_data.realtime import QuoteError, SharedRateLimiter

NOW = datetime(2026, 12, 14, 10, 0, tzinfo=TPE)
REASONS = dict(technical_reason="站上月線、KD 黃金交叉", news_reason="無重大負面新聞")


# ---------------------------------------------------------------------------
# 測試工具
# ---------------------------------------------------------------------------

class FakePrices:
    mode = "live"

    def __init__(self, prices=None, tradable=True, error=None):
        self.prices = prices if prices is not None else {"2330": 100.0}
        self.tradable = tradable
        self.error = error
        self.requests = []

    async def get_quotes(self, codes):
        self.requests.append(list(codes))
        if self.error:
            raise self.error
        return {c: acc.Quote(self.prices[c], "last_trade", f"股票{c}", "2026-12-14 10:00:00")
                for c in codes if c in self.prices}

    async def can_trade(self):
        return (True, "交易時段中。") if self.tradable else (False, "已收盤（13:30 收盤）")


class Clock:
    def __init__(self, t=NOW):
        self.t = t

    def __call__(self):
        return self.t


def make_service(tmp_path, prices=None, cash=1_000_000, clock=None, **rules):
    store = AccountStore(tmp_path / "account.json", cash)
    return PaperAccountService(store, prices or FakePrices(), acc.AccountRules(**rules), now=clock or Clock())


async def approve(svc, symbol="2330", side="buy", shares=1000) -> str:
    r = await svc.check_order_risk(symbol, side, shares)
    assert r["passed"], r
    return r["approval_id"]


async def buy(svc, symbol="2330", shares=1000, **kw):
    aid = await approve(svc, symbol, "buy", shares)
    return await svc.place_order(symbol, "buy", shares, risk_approval_id=aid, **{**REASONS, **kw})


def req(side="buy", shares=1000, symbol="2330", **kw):
    return acc.OrderRequest(symbol=symbol, side=side, shares=shares,
                            **{**REASONS, "risk_approval_id": "RA-test", **kw})


def quote(price):
    return acc.Quote(price, "last_trade", "台積電")


# ---------------------------------------------------------------------------
# 存檔
# ---------------------------------------------------------------------------

def test_store_creates_new_account(tmp_path):
    store = AccountStore(tmp_path / "a.json", 500_000)
    state = store.load()
    assert state["cash"] == 500_000 and state["positions"] == {} and state["risk_approvals"] == []
    assert (tmp_path / "a.json").exists()


def test_store_roundtrip(tmp_path):
    store = AccountStore(tmp_path / "a.json", 1_000_000)
    state = store.load()
    state["cash"] = 123.45
    store.save(state)
    assert store.load()["cash"] == 123.45
    assert not (tmp_path / "a.json.tmp").exists()


def test_store_upgrades_step4_file(tmp_path):
    state = new_state(1_000_000)
    del state["risk_approvals"]
    (tmp_path / "a.json").write_text(json.dumps(state), encoding="utf-8")
    assert AccountStore(tmp_path / "a.json", 1).load()["risk_approvals"] == []


def test_store_corrupted_file_is_not_overwritten(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("{ broken", encoding="utf-8")
    with pytest.raises(AccountStoreError):
        AccountStore(path, 1_000_000).load()
    assert path.read_text(encoding="utf-8") == "{ broken"


def test_store_reset_keeps_backup(tmp_path):
    store = AccountStore(tmp_path / "a.json", 1_000_000)
    store.load()
    assert store.reset(200_000)["cash"] == 200_000
    assert len(list(tmp_path.glob("a.json.bak-*"))) == 1


async def test_store_lock(tmp_path):
    store = AccountStore(tmp_path / "a.json", 1)
    async with store.locked():
        pass
    async with store.locked():  # 釋放後可以再次取得
        pass
    assert (tmp_path / "a.json.lock").exists()


# ---------------------------------------------------------------------------
# 請求檢查（核心規則 2）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["technical_reason", "news_reason"])
def test_reasons_are_required(field):
    with pytest.raises(acc.OrderRejected, match="理由"):
        acc.validate_request(req(**{field: "  "}), acc.AccountRules())


def test_approval_id_required():
    with pytest.raises(acc.OrderRejected, match="風控核准"):
        acc.validate_request(req(risk_approval_id=""), acc.AccountRules())


def test_board_lot_only():
    with pytest.raises(acc.OrderRejected, match="整張"):
        acc.validate_request(req(shares=500), acc.AccountRules())
    acc.validate_request(req(shares=500), acc.AccountRules(allow_odd_lot=True))


@pytest.mark.parametrize("bad", [dict(side="short"), dict(shares=0), dict(shares=-1000), dict(limit_price=0)])
def test_invalid_request(bad):
    with pytest.raises(acc.OrderRejected):
        acc.validate_request(req(**bad), acc.AccountRules())


# ---------------------------------------------------------------------------
# 成交與損益（數字皆為手算）
# ---------------------------------------------------------------------------

def test_buy_updates_cash_and_position():
    state = new_state(1_000_000)
    fill = acc.execute_order(state, req(), quote(100), acc.AccountRules())
    assert fill["net"] == 100_142 and fill["commission"] == 142
    assert state["cash"] == 899_858
    assert state["positions"]["2330"] == {"name": "台積電", "shares": 1000, "avg_cost": 100.142}


def test_buy_then_sell_realized_pnl():
    state = new_state(1_000_000)
    acc.execute_order(state, req(shares=2000), quote(100), acc.AccountRules())
    assert state["positions"]["2330"]["avg_cost"] == pytest.approx(100.1425)
    fill = acc.execute_order(state, req("sell", 1000), quote(110), acc.AccountRules())
    assert fill["net"] == 109_514 and fill["tax"] == 330
    assert fill["realized_pnl"] == pytest.approx(9_371.5)
    assert state["positions"]["2330"]["avg_cost"] == pytest.approx(100.1425)
    acc.execute_order(state, req("sell", 1000), quote(110), acc.AccountRules())
    assert "2330" not in state["positions"]


def test_insufficient_cash_leaves_state_unchanged():
    state = new_state(100_000)
    with pytest.raises(acc.OrderRejected, match="現金不足"):
        acc.execute_order(state, req(), quote(100), acc.AccountRules())
    assert state["cash"] == 100_000 and state["positions"] == {}


def test_sell_more_than_held():
    with pytest.raises(acc.OrderRejected, match="持股不足"):
        acc.execute_order(new_state(1_000_000), req("sell"), quote(100), acc.AccountRules())


def test_limit_price():
    state = new_state(1_000_000)
    with pytest.raises(acc.OrderRejected, match="高於買進限價"):
        acc.execute_order(state, req(limit_price=99), quote(100), acc.AccountRules())
    acc.execute_order(state, req(limit_price=100), quote(100), acc.AccountRules())
    with pytest.raises(acc.OrderRejected, match="低於賣出限價"):
        acc.execute_order(state, req("sell", limit_price=101), quote(100), acc.AccountRules())


def test_account_summary():
    state = new_state(1_000_000)
    acc.execute_order(state, req(), quote(100), acc.AccountRules())
    s = acc.account_summary(state, {"2330": quote(110)})
    assert s["market_value"] == 110_000
    assert s["equity"] == pytest.approx(899_858 + 110_000)
    assert s["positions"][0]["net"] == pytest.approx(9_372)
    assert acc.account_summary(state, {})["positions"][0]["price_source"] == "avg_cost"


# ---------------------------------------------------------------------------
# 風控核准單號（核心規則 3：否決權由程式強制執行）
# ---------------------------------------------------------------------------

async def test_risk_check_issues_approval(tmp_path):
    svc = make_service(tmp_path)
    r = await svc.check_order_risk("2330", "buy", 1000)
    assert r["ok"] and r["passed"] and r["approval_id"].startswith("RA-20261214100000-")
    assert r["approval_expires_at"] == "2026-12-14 10:10:00"
    assert r["max_buy_shares"] == 2000          # 總資產 100 萬 × 20% ÷ 100 元 = 2 張
    saved = json.loads((tmp_path / "account.json").read_text(encoding="utf-8"))
    assert saved["risk_approvals"][0]["id"] == r["approval_id"]


async def test_risk_check_failure_gives_no_approval(tmp_path):
    svc = make_service(tmp_path)
    r = await svc.check_order_risk("2330", "buy", 3000)  # 30% > 20%
    assert r["ok"] and r["passed"] is False and r["approval_id"] is None
    failed = [c["rule"] for c in r["checks"] if not c["passed"]]
    assert failed == ["單一個股部位上限"]
    assert json.loads((tmp_path / "account.json").read_text(encoding="utf-8"))["risk_approvals"] == []


async def test_risk_check_odd_lot_fails(tmp_path):
    r = await make_service(tmp_path).check_order_risk("2330", "buy", 500)
    assert r["passed"] is False and any(c["rule"] == "整張交易" for c in r["checks"])


async def test_risk_check_market_closed_warns(tmp_path):
    r = await make_service(tmp_path, FakePrices(tradable=False)).check_order_risk("2330", "buy", 1000)
    assert r["passed"] and any("無法成交" in w for w in r["warnings"])


async def test_risk_check_quote_error(tmp_path):
    r = await make_service(tmp_path, FakePrices(error=QuoteError("timeout"))).check_order_risk("2330", "buy", 1000)
    assert r["ok"] is False and "replay" in r["suggestion"]


async def test_risk_check_invalid_input(tmp_path):
    svc = make_service(tmp_path)
    assert (await svc.check_order_risk("abc", "buy", 1000))["ok"] is False
    assert (await svc.check_order_risk("2330", "short", 1000))["ok"] is False


async def test_order_without_valid_approval_is_rejected(tmp_path):
    svc = make_service(tmp_path)
    r = await svc.place_order("2330", "buy", 1000, risk_approval_id="RA-made-up", **REASONS)
    assert r["status"] == "rejected" and "不存在" in r["error"]
    assert json.loads((tmp_path / "account.json").read_text(encoding="utf-8"))["cash"] == 1_000_000


async def test_approval_cannot_be_reused(tmp_path):
    svc = make_service(tmp_path)
    aid = await approve(svc)
    assert (await svc.place_order("2330", "buy", 1000, risk_approval_id=aid, **REASONS))["status"] == "filled"
    r = await svc.place_order("2330", "buy", 1000, risk_approval_id=aid, **REASONS)
    assert r["status"] == "rejected" and "不可重複使用" in r["error"]


async def test_approval_expires(tmp_path):
    clock = Clock()
    svc = make_service(tmp_path, clock=clock)
    aid = await approve(svc)
    clock.t = NOW + timedelta(minutes=11)
    r = await svc.place_order("2330", "buy", 1000, risk_approval_id=aid, **REASONS)
    assert r["status"] == "rejected" and "過期" in r["error"]


async def test_approval_must_match_order(tmp_path):
    svc = make_service(tmp_path, FakePrices({"2330": 100.0, "2317": 100.0}))
    aid = await approve(svc, "2330", "buy", 1000)
    r = await svc.place_order("2317", "buy", 1000, risk_approval_id=aid, **REASONS)
    assert "不符" in r["error"]
    r = await svc.place_order("2330", "buy", 2000, risk_approval_id=aid, **REASONS)
    assert "超過風控核准" in r["error"]
    # 股數少於核准股數可以成交
    assert (await svc.place_order("2330", "buy", 1000, risk_approval_id=aid, **REASONS))["status"] == "filled"


async def test_recheck_at_fill_when_price_jumps(tmp_path):
    prices = FakePrices()
    svc = make_service(tmp_path, prices)
    aid = await approve(svc, shares=2000)       # 100 元 × 2000 = 20%，剛好通過
    prices.prices["2330"] = 110.0               # 核准後漲價 → 22%，超過上限
    r = await svc.place_order("2330", "buy", 2000, risk_approval_id=aid, **REASONS)
    assert r["status"] == "rejected" and "成交前風控複核未通過" in r["error"]


async def test_filled_order_records_risk_checks(tmp_path):
    svc = make_service(tmp_path)
    r = await buy(svc)
    assert r["status"] == "filled"
    reasons = r["order"]["reasons"]
    assert reasons["risk_approval_id"].startswith("RA-")
    assert any("單一個股部位上限" in c for c in reasons["risk_checks"])
    saved = json.loads((tmp_path / "account.json").read_text(encoding="utf-8"))
    assert saved["risk_approvals"][0]["used_by_order"] == r["order"]["id"]


async def test_daily_order_limit(tmp_path):
    svc = make_service(tmp_path, cash=10_000_000, risk=acc.RiskRules(max_orders_per_day=2))
    await buy(svc)
    await buy(svc)
    r = await svc.check_order_risk("2330", "buy", 1000)
    assert r["passed"] is False and any(c["rule"] == "每日下單次數" and not c["passed"] for c in r["checks"])


async def test_positions_risk(tmp_path):
    prices = FakePrices()
    svc = make_service(tmp_path, prices)
    await buy(svc)
    prices.prices["2330"] = 90.0   # 均價 100.142 → -10.13%
    r = await svc.check_positions_risk()
    p = r["positions"][0]
    assert p["stop_loss_triggered"] is True and p["pnl_pct"] == pytest.approx(-10.13)


# ---------------------------------------------------------------------------
# Service：其他下單流程
# ---------------------------------------------------------------------------

async def test_place_order_filled_and_persisted(tmp_path):
    svc = make_service(tmp_path)
    r = await buy(svc, symbol="2330.TW")
    assert r["ok"] and r["status"] == "filled"
    assert r["order"]["symbol"] == "2330" and r["order"]["reasons"]["technical"] == REASONS["technical_reason"]
    saved = json.loads((tmp_path / "account.json").read_text(encoding="utf-8"))
    assert saved["positions"]["2330"]["shares"] == 1000 and len(saved["orders"]) == 1


async def test_rejected_without_quote_request(tmp_path):
    prices = FakePrices()
    svc = make_service(tmp_path, prices)
    await svc.place_order("2330", "buy", 1000, risk_approval_id="", **REASONS)
    assert prices.requests == []  # 沒有核准單號就不浪費 mis 請求額度


async def test_market_closed_rejects_with_suggestion(tmp_path):
    prices = FakePrices()
    svc = make_service(tmp_path, prices)
    aid = await approve(svc)
    prices.tradable = False
    r = await svc.place_order("2330", "buy", 1000, risk_approval_id=aid, **REASONS)
    assert r["status"] == "rejected" and "replay" in r["suggestion"]


async def test_quote_error_rejects_with_suggestion(tmp_path):
    prices = FakePrices()
    svc = make_service(tmp_path, prices)
    aid = await approve(svc)
    prices.error = QuoteError("timeout")
    r = await svc.place_order("2330", "buy", 1000, risk_approval_id=aid, **REASONS)
    assert r["status"] == "rejected" and "replay" in r["suggestion"]


async def test_invalid_symbol_not_recorded(tmp_path):
    svc = make_service(tmp_path)
    assert (await svc.place_order("abc", "buy", 1000, risk_approval_id="x", **REASONS))["ok"] is False
    assert (await svc.get_order_history())["count"] == 0


async def test_get_account_falls_back_when_quote_fails(tmp_path):
    prices = FakePrices()
    svc = make_service(tmp_path, prices)
    await buy(svc)
    prices.error = QuoteError("timeout")
    r = await svc.get_account()
    assert r["ok"] and "warning" in r and r["positions"][0]["price_source"] == "avg_cost"


async def test_order_history_filters(tmp_path):
    svc = make_service(tmp_path, FakePrices({"2330": 100.0, "2317": 100.0}))
    await buy(svc, "2330")
    await svc.place_order("2317", "buy", 1000, risk_approval_id="bogus", **REASONS)
    await buy(svc, "2317")
    assert (await svc.get_order_history())["count"] == 3
    assert (await svc.get_order_history(symbol="2317"))["count"] == 2
    assert (await svc.get_order_history(status="rejected"))["count"] == 1
    assert (await svc.get_order_history(status="bogus"))["ok"] is False


async def test_corrupted_account_returns_error(tmp_path):
    (tmp_path / "account.json").write_text("not json", encoding="utf-8")
    svc = make_service(tmp_path)
    assert (await svc.get_account())["ok"] is False
    assert (await svc.check_order_risk("2330", "buy", 1000))["ok"] is False
    r = await svc.place_order("2330", "buy", 1000, risk_approval_id="x", **REASONS)
    assert r["status"] == "error"


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

async def test_mcp_tools(tmp_path):
    async with Client(create_server(make_service(tmp_path))) as c:
        names = {t.name for t in await c.list_tools()}
        assert names == {"get_account", "get_order_history", "check_order_risk",
                         "check_positions_risk", "place_order"}  # 沒有 reset
        risk = (await c.call_tool("check_order_risk", {"symbol": "2330", "side": "buy", "shares": 1000})).data
        r = (await c.call_tool("place_order", {"symbol": "2330", "side": "buy", "shares": 1000,
                                               "risk_approval_id": risk["approval_id"], **REASONS})).data
        assert r["status"] == "filled"
        a = (await c.call_tool("get_account", {})).data
        assert a["positions"][0]["shares"] == 1000 and a["cash"] == 899_858


# ---------------------------------------------------------------------------
# 跨 process 共用限速器
# ---------------------------------------------------------------------------

async def test_shared_rate_limiter(tmp_path):
    t = {"now": 1000.0}
    slept = []

    async def fake_sleep(s):
        slept.append(round(s, 3))

    path = tmp_path / "rate"
    a = SharedRateLimiter(path, 5.0, clock=lambda: t["now"], sleep=fake_sleep)
    b = SharedRateLimiter(path, 5.0, clock=lambda: t["now"], sleep=fake_sleep)
    assert await a.acquire() == 0
    assert await b.acquire() == 5.0
    assert await a.acquire() == 10.0
    t["now"] = 1100.0
    assert await b.acquire() == 0
    assert slept == [5.0, 10.0]


async def test_shared_rate_limiter_ignores_corrupt_state(tmp_path):
    path = tmp_path / "rate"
    path.write_text("garbage")
    assert await SharedRateLimiter(path, 5.0, clock=lambda: 1000.0).acquire() == 0
