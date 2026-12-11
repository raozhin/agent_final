"""模擬帳戶 MCP Server 單元測試：報價以假資料取代，帳戶檔寫在 pytest 的暫存資料夾。"""

import json
from datetime import datetime

import pytest
from fastmcp import Client

from mcp_servers.paper_account import account as acc
from mcp_servers.paper_account.server import PaperAccountService, create_server
from mcp_servers.paper_account.store import AccountStore, AccountStoreError
from mcp_servers.twstock_data.market_hours import TPE
from mcp_servers.twstock_data.realtime import QuoteError, SharedRateLimiter

NOW = datetime(2026, 12, 14, 10, 0, tzinfo=TPE)
REASONS = dict(technical_reason="站上月線、KD 黃金交叉", news_reason="無重大負面新聞",
               risk_reason="部位 10%，未超過上限 20%")


# ---------------------------------------------------------------------------
# 測試工具
# ---------------------------------------------------------------------------

class FakePrices:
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


def make_service(tmp_path, prices=None, cash=1_000_000, **rules):
    store = AccountStore(tmp_path / "account.json", cash)
    return PaperAccountService(store, prices or FakePrices(), acc.AccountRules(**rules), now=lambda: NOW)


def req(side="buy", shares=1000, symbol="2330", **kw):
    data = {**REASONS, "risk_check_passed": True, **kw}
    return acc.OrderRequest(symbol=symbol, side=side, shares=shares, **data)


def quote(price):
    return acc.Quote(price, "last_trade", "台積電")


# ---------------------------------------------------------------------------
# 存檔
# ---------------------------------------------------------------------------

def test_store_creates_new_account(tmp_path):
    store = AccountStore(tmp_path / "a.json", 500_000)
    state = store.load()
    assert state["cash"] == 500_000 and state["positions"] == {} and state["orders"] == []
    assert (tmp_path / "a.json").exists()


def test_store_roundtrip(tmp_path):
    store = AccountStore(tmp_path / "a.json", 1_000_000)
    state = store.load()
    state["cash"] = 123.45
    store.save(state)
    assert store.load()["cash"] == 123.45
    assert not (tmp_path / "a.json.tmp").exists()  # 暫存檔已被取代


def test_store_corrupted_file_is_not_overwritten(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("{ broken", encoding="utf-8")
    with pytest.raises(AccountStoreError):
        AccountStore(path, 1_000_000).load()
    assert path.read_text(encoding="utf-8") == "{ broken"


def test_store_reset_keeps_backup(tmp_path):
    store = AccountStore(tmp_path / "a.json", 1_000_000)
    store.load()
    state = store.reset(200_000)
    assert state["cash"] == 200_000
    assert len(list(tmp_path.glob("a.json.bak-*"))) == 1


# ---------------------------------------------------------------------------
# 下單檢查（核心規則 2、3）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["technical_reason", "news_reason", "risk_reason"])
def test_reasons_are_required(field):
    with pytest.raises(acc.OrderRejected, match="理由"):
        acc.validate_request(req(**{field: "  "}), acc.AccountRules())


def test_risk_veto():
    with pytest.raises(acc.OrderRejected, match="風控未通過"):
        acc.validate_request(req(risk_check_passed=False), acc.AccountRules())


def test_board_lot_only():
    with pytest.raises(acc.OrderRejected, match="整張"):
        acc.validate_request(req(shares=500), acc.AccountRules())
    acc.validate_request(req(shares=500), acc.AccountRules(allow_odd_lot=True))  # 開放零股則可


@pytest.mark.parametrize("bad", [dict(side="short"), dict(shares=0), dict(shares=-1000), dict(limit_price=0)])
def test_invalid_request(bad):
    with pytest.raises(acc.OrderRejected):
        acc.validate_request(req(**bad), acc.AccountRules())


# ---------------------------------------------------------------------------
# 成交與損益（數字皆為手算）
# ---------------------------------------------------------------------------

def test_buy_updates_cash_and_position():
    from mcp_servers.paper_account.store import new_state

    state = new_state(1_000_000)
    fill = acc.execute_order(state, req(), quote(100), acc.AccountRules())
    # 100 × 1000 = 100000，手續費 142 → 實付 100142
    assert fill["net"] == 100_142 and fill["commission"] == 142
    assert state["cash"] == 899_858
    assert state["positions"]["2330"] == {"name": "台積電", "shares": 1000, "avg_cost": 100.142}


def test_buy_then_sell_realized_pnl():
    from mcp_servers.paper_account.store import new_state

    state = new_state(1_000_000)
    acc.execute_order(state, req(shares=2000), quote(100), acc.AccountRules())
    # 2000 股 × 100 = 200000，手續費 285 → 均價 100.1425
    assert state["positions"]["2330"]["avg_cost"] == pytest.approx(100.1425)

    fill = acc.execute_order(state, req("sell", 1000), quote(110), acc.AccountRules())
    # 賣 1000 股 @110：實收 109514；成本 100142.5 → 已實現 9371.5
    assert fill["net"] == 109_514 and fill["tax"] == 330
    assert fill["realized_pnl"] == pytest.approx(9_371.5)
    assert state["realized_pnl"] == pytest.approx(9_371.5)
    assert state["positions"]["2330"]["shares"] == 1000
    assert state["positions"]["2330"]["avg_cost"] == pytest.approx(100.1425)  # 賣出不改均價

    acc.execute_order(state, req("sell", 1000), quote(110), acc.AccountRules())
    assert "2330" not in state["positions"]  # 賣光後移除持股
    assert state["cash"] == pytest.approx(1_000_000 - 200_285 + 109_514 * 2)


def test_insufficient_cash_leaves_state_unchanged():
    from mcp_servers.paper_account.store import new_state

    state = new_state(100_000)
    with pytest.raises(acc.OrderRejected, match="現金不足"):
        acc.execute_order(state, req(), quote(100), acc.AccountRules())  # 需 100142
    assert state["cash"] == 100_000 and state["positions"] == {}


def test_sell_more_than_held():
    from mcp_servers.paper_account.store import new_state

    state = new_state(1_000_000)
    with pytest.raises(acc.OrderRejected, match="持股不足"):
        acc.execute_order(state, req("sell"), quote(100), acc.AccountRules())


def test_limit_price():
    from mcp_servers.paper_account.store import new_state

    state = new_state(1_000_000)
    with pytest.raises(acc.OrderRejected, match="高於買進限價"):
        acc.execute_order(state, req(limit_price=99), quote(100), acc.AccountRules())
    acc.execute_order(state, req(limit_price=100), quote(100), acc.AccountRules())
    with pytest.raises(acc.OrderRejected, match="低於賣出限價"):
        acc.execute_order(state, req("sell", limit_price=101), quote(100), acc.AccountRules())


def test_account_summary():
    from mcp_servers.paper_account.store import new_state

    state = new_state(1_000_000)
    acc.execute_order(state, req(), quote(100), acc.AccountRules())
    s = acc.account_summary(state, {"2330": quote(110)})
    assert s["market_value"] == 110_000
    assert s["equity"] == pytest.approx(899_858 + 110_000)
    assert s["positions"][0]["net"] == pytest.approx(9_372)
    assert s["total_return_pct"] == pytest.approx(0.99)

    # 沒有報價時以均價估算
    s = acc.account_summary(state, {})
    assert s["positions"][0]["price_source"] == "avg_cost"


# ---------------------------------------------------------------------------
# Service：下單流程與紀錄
# ---------------------------------------------------------------------------

async def test_place_order_filled_and_persisted(tmp_path):
    svc = make_service(tmp_path)
    r = await svc.place_order("2330.TW", "BUY", 1000, risk_check_passed=True, **REASONS)
    assert r["ok"] and r["status"] == "filled"
    order = r["order"]
    assert order["symbol"] == "2330" and order["side"] == "buy"
    assert order["reasons"]["technical"] == REASONS["technical_reason"]
    assert order["fill"]["price"] == 100.0 and order["id"] == "20261214-100000-0001"

    saved = json.loads((tmp_path / "account.json").read_text(encoding="utf-8"))
    assert saved["positions"]["2330"]["shares"] == 1000
    assert len(saved["orders"]) == 1


async def test_rejected_order_is_recorded(tmp_path):
    svc = make_service(tmp_path)
    r = await svc.place_order("2330", "buy", 1000, risk_check_passed=False, **REASONS)
    assert r["ok"] is False and r["status"] == "rejected" and "風控未通過" in r["error"]
    saved = json.loads((tmp_path / "account.json").read_text(encoding="utf-8"))
    assert saved["orders"][0]["status"] == "rejected"
    assert saved["cash"] == 1_000_000


async def test_risk_rejection_skips_quote_request(tmp_path):
    prices = FakePrices()
    svc = make_service(tmp_path, prices)
    await svc.place_order("2330", "buy", 1000, risk_check_passed=False, **REASONS)
    assert prices.requests == []  # 不必要的請求一律不發，節省 mis 請求額度


async def test_market_closed_rejects_with_suggestion(tmp_path):
    svc = make_service(tmp_path, FakePrices(tradable=False))
    r = await svc.place_order("2330", "buy", 1000, risk_check_passed=True, **REASONS)
    assert r["status"] == "rejected" and "replay" in r["suggestion"]


async def test_quote_error_rejects_with_suggestion(tmp_path):
    svc = make_service(tmp_path, FakePrices(error=QuoteError("timeout")))
    r = await svc.place_order("2330", "buy", 1000, risk_check_passed=True, **REASONS)
    assert r["status"] == "rejected" and "replay" in r["suggestion"]


async def test_unknown_symbol_rejected(tmp_path):
    svc = make_service(tmp_path)
    r = await svc.place_order("9999", "buy", 1000, risk_check_passed=True, **REASONS)
    assert r["status"] == "rejected" and "查無" in r["error"]


async def test_invalid_symbol_not_recorded(tmp_path):
    svc = make_service(tmp_path)
    r = await svc.place_order("abc", "buy", 1000, risk_check_passed=True, **REASONS)
    assert r["ok"] is False
    assert (await svc.get_order_history())["count"] == 0


async def test_get_account_falls_back_when_quote_fails(tmp_path):
    prices = FakePrices()
    svc = make_service(tmp_path, prices)
    await svc.place_order("2330", "buy", 1000, risk_check_passed=True, **REASONS)
    prices.error = QuoteError("timeout")
    r = await svc.get_account()
    assert r["ok"] and "warning" in r and r["positions"][0]["price_source"] == "avg_cost"


async def test_order_history_filters(tmp_path):
    svc = make_service(tmp_path, FakePrices({"2330": 100.0, "2317": 200.0}))
    await svc.place_order("2330", "buy", 1000, risk_check_passed=True, **REASONS)
    await svc.place_order("2317", "buy", 1000, risk_check_passed=False, **REASONS)
    await svc.place_order("2317", "buy", 1000, risk_check_passed=True, **REASONS)
    assert (await svc.get_order_history())["count"] == 3
    assert (await svc.get_order_history(symbol="2317"))["count"] == 2
    assert (await svc.get_order_history(status="rejected"))["count"] == 1
    assert (await svc.get_order_history(limit=1))["orders"][0]["symbol"] == "2317"
    assert (await svc.get_order_history(status="bogus"))["ok"] is False


async def test_corrupted_account_returns_error(tmp_path):
    (tmp_path / "account.json").write_text("not json", encoding="utf-8")
    svc = make_service(tmp_path)
    assert (await svc.get_account())["ok"] is False
    r = await svc.place_order("2330", "buy", 1000, risk_check_passed=True, **REASONS)
    assert r["ok"] is False and r["status"] == "error"


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

async def test_mcp_tools(tmp_path):
    async with Client(create_server(make_service(tmp_path))) as c:
        names = {t.name for t in await c.list_tools()}
        assert names == {"get_account", "place_order", "get_order_history"}  # 沒有 reset
        r = (await c.call_tool("place_order", {"symbol": "2330", "side": "buy", "shares": 1000,
                                               "risk_check_passed": True, **REASONS})).data
        assert r["status"] == "filled"
        a = (await c.call_tool("get_account", {})).data
        assert a["positions"][0]["shares"] == 1000 and a["cash"] == 899_858


# ---------------------------------------------------------------------------
# 跨 process 共用限速器（以兩個實例共用同一個狀態檔模擬兩個 process）
# ---------------------------------------------------------------------------

async def test_shared_rate_limiter(tmp_path):
    t = {"now": 1000.0}
    slept = []

    async def fake_sleep(s):
        slept.append(round(s, 3))

    path = tmp_path / "rate"
    a = SharedRateLimiter(path, 5.0, clock=lambda: t["now"], sleep=fake_sleep)
    b = SharedRateLimiter(path, 5.0, clock=lambda: t["now"], sleep=fake_sleep)

    assert await a.acquire() == 0          # A 拿到 1000
    assert await b.acquire() == 5.0        # B 預約 1005，等 5 秒
    assert await a.acquire() == 10.0       # A 再預約 1010，等 10 秒
    t["now"] = 1100.0
    assert await b.acquire() == 0          # 早已過了排程時間，不必等
    assert slept == [5.0, 10.0]


async def test_shared_rate_limiter_ignores_corrupt_state(tmp_path):
    path = tmp_path / "rate"
    path.write_text("garbage")
    lim = SharedRateLimiter(path, 5.0, clock=lambda: 1000.0)
    assert await lim.acquire() == 0
