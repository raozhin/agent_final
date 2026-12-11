"""台股資料 MCP Server 單元測試：全部以假資料取代網路，不實際連線。"""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from fastmcp import Client

from mcp_servers.twstock_data import history as hist
from mcp_servers.twstock_data import market_hours as mh
from mcp_servers.twstock_data import realtime as rt
from mcp_servers.twstock_data.server import TwStockService, create_server


# ---------------------------------------------------------------------------
# 測試工具
# ---------------------------------------------------------------------------

class FakeClock:
    """可控制的時鐘：sleep 會直接把時間往前推，不真的等待。"""

    def __init__(self, t: float = 1000.0):
        self.t = t
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds


def mis_item(code="2330", name="台積電", ex="tse", z="2010.0000", a="2015.0000_2020.0000_",
             b="2010.0000_2005.0000_", y="2110.0000"):
    """模擬 mis.twse 回傳的單檔資料（欄位取自實際回應）。"""
    return {
        "c": code, "n": name, "ex": ex, "z": z, "a": a, "b": b, "y": y,
        "o": "2010.0000", "h": "2035.0000", "l": "2000.0000", "v": "32658",
        "u": "2320.0000", "w": "1900.0000", "tlong": "1796970600000",
    }


def mis_response(*items):
    # 不存在的市場別會回傳 c="" 的空資料
    return {"rtcode": "0000", "rtmessage": "OK", "msgArray": [*items, {"c": "", "z": "-"}]}


class FakeFetch:
    """假的 fetch_json：記錄呼叫次數，依序回傳設定好的結果（或丟例外）。"""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    async def __call__(self, url, params=None, timeout=None):
        self.calls.append((url, params or {}))
        resp = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(resp, Exception):
            raise resp
        return resp


def make_client(fetch, clock):
    return rt.RealtimeQuoteClient(
        fetch,
        limiter=rt.RateLimiter(5.0, clock=clock, sleep=clock.sleep),
        cache=rt.TTLCache(5.0, clock=clock),
    )


def tpe(*args) -> datetime:
    return datetime(*args, tzinfo=mh.TPE)


# ---------------------------------------------------------------------------
# 股票代號
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [("2330", "2330"), (" 2330.TW ", "2330"),
                                          ("6488.two", "6488"), ("00631l", "00631L")])
def test_normalize_symbol(raw, expected):
    assert rt.normalize_symbol(raw) == expected


@pytest.mark.parametrize("bad", ["", "abc", "23", "2330; DROP"])
def test_normalize_symbol_invalid(bad):
    with pytest.raises(ValueError):
        rt.normalize_symbol(bad)


# ---------------------------------------------------------------------------
# 報價解析：沒有成交價時的推估
# ---------------------------------------------------------------------------

def test_parse_quote_last_trade():
    q = rt.parse_quote(mis_item())
    assert q["price"] == 2010.0 and q["price_source"] == "last_trade"
    assert q["best_bid"] == 2010.0 and q["best_ask"] == 2015.0
    assert q["change"] == -100.0 and q["change_pct"] == pytest.approx(-4.74)
    assert q["volume_lots"] == 32658
    assert q["quote_time"] == "2026-12-11 14:30:00"


def test_parse_quote_no_trade_uses_mid():
    q = rt.parse_quote(mis_item(z="-"))
    assert q["price"] == pytest.approx(2012.5) and q["price_source"] == "mid_quote"
    assert q["last_trade"] is None


def test_parse_quote_one_side_only():
    # 漲停鎖死：只有買單，賣價為 "-"
    q = rt.parse_quote(mis_item(z="-", a="-", b="2320.0000_"))
    assert q["price"] == 2320.0 and q["price_source"] == "best_bid"


def test_parse_quote_falls_back_to_prev_close():
    q = rt.parse_quote(mis_item(z="-", a="-", b="-"))
    assert q["price"] == 2110.0 and q["price_source"] == "prev_close"


# ---------------------------------------------------------------------------
# 限速與快取
# ---------------------------------------------------------------------------

async def test_rate_limiter_waits_between_requests():
    clock = FakeClock()
    limiter = rt.RateLimiter(5.0, clock=clock, sleep=clock.sleep)
    assert await limiter.acquire() == 0
    clock.t += 2
    assert await limiter.acquire() == pytest.approx(3.0)   # 只過了 2 秒，要再等 3 秒
    clock.t += 10
    assert await limiter.acquire() == 0


def test_ttl_cache_expires():
    clock = FakeClock()
    cache = rt.TTLCache(5.0, clock=clock)
    cache.set("a", 1)
    clock.t += 4.9
    assert cache.get("a") == 1
    clock.t += 0.1
    assert cache.get("a") is None


async def test_quote_cache_avoids_second_request():
    clock = FakeClock()
    fetch = FakeFetch(mis_response(mis_item()))
    client = make_client(fetch, clock)

    await client.get_quotes(["2330"])
    clock.t += 3
    await client.get_quotes(["2330.TW"])          # 5 秒內：走快取
    assert len(fetch.calls) == 1

    clock.t += 3                                    # 超過 5 秒：重新請求
    await client.get_quotes(["2330"])
    assert len(fetch.calls) == 2
    assert clock.slept == []                        # 距上次請求已 6 秒，不需等待


async def test_multiple_symbols_share_one_request():
    clock = FakeClock()
    fetch = FakeFetch(mis_response(mis_item(), mis_item(code="6488", name="環球晶", ex="otc")))
    client = make_client(fetch, clock)

    quotes = await client.get_quotes(["2330", "6488", "2330"])
    assert list(quotes) == ["2330", "6488"]
    assert len(fetch.calls) == 1
    ex_ch = fetch.calls[0][1]["ex_ch"]
    assert ex_ch == "tse_2330.tw|otc_2330.tw|tse_6488.tw|otc_6488.tw"


async def test_unknown_symbol_is_omitted():
    client = make_client(FakeFetch(mis_response()), FakeClock())
    assert await client.get_quotes(["9999"]) == {}


async def test_network_error_raises_quote_error():
    client = make_client(FakeFetch(TimeoutError("timeout")), FakeClock())
    with pytest.raises(rt.QuoteError):
        await client.get_quotes(["2330"])


async def test_bad_rtcode_raises_quote_error():
    client = make_client(FakeFetch({"rtcode": "5000", "rtmessage": "busy"}), FakeClock())
    with pytest.raises(rt.QuoteError, match="busy"):
        await client.get_quotes(["2330"])


async def test_too_many_symbols():
    client = make_client(FakeFetch(mis_response()), FakeClock())
    with pytest.raises(ValueError):
        await client.get_quotes([str(1000 + i) for i in range(21)])


# ---------------------------------------------------------------------------
# 交易時段
# ---------------------------------------------------------------------------

def test_roc_to_date():
    assert mh.roc_to_date("1160101") == date(2027, 1, 1)
    with pytest.raises(ValueError):
        mh.roc_to_date("20270101")


def test_parse_holidays_excludes_trading_days():
    rows = [
        {"Name": "中華民國開國紀念日", "Date": "1160101"},
        {"Name": "國曆新年開始交易日", "Date": "1160104"},
        {"Name": "農曆春節前最後交易日", "Date": "1160201"},
        {"Name": "市場無交易，僅辦理結算交割作業。", "Date": "1160202"},
    ]
    holidays = mh.parse_holidays(rows)
    assert set(holidays) == {date(2027, 1, 1), date(2027, 2, 2)}


@pytest.mark.parametrize("now,reason,is_open", [
    (tpe(2026, 12, 11, 10, 0), "open", True),         # 週五盤中
    (tpe(2026, 12, 11, 9, 0), "open", True),          # 剛開盤
    (tpe(2026, 12, 11, 13, 30), "open", True),        # 收盤那一刻
    (tpe(2026, 12, 11, 8, 59), "before_open", False),
    (tpe(2026, 12, 11, 13, 31), "after_close", False),
    (tpe(2026, 12, 12, 10, 0), "weekend", False),     # 週六
])
def test_market_status(now, reason, is_open):
    s = mh.market_status(now)
    assert s["reason"] == reason and s["is_open"] is is_open


def test_market_status_holiday():
    s = mh.market_status(tpe(2027, 1, 1, 10, 0), {date(2027, 1, 1): "開國紀念日"})
    assert s["reason"] == "holiday" and "replay" in s["message"]


async def test_holiday_calendar_degrades_on_error():
    cal = mh.HolidayCalendar(FakeFetch(ConnectionError("down")), clock=FakeClock())
    assert await cal.get() == {}
    assert cal.last_error is not None


# ---------------------------------------------------------------------------
# 歷史 K 線
# ---------------------------------------------------------------------------

def yf_frame(n: int, last_day: str) -> pd.DataFrame:
    """模擬 yfinance 回傳：大寫欄位、台北時區的日期索引。"""
    idx = pd.bdate_range(end=last_day, periods=n, tz="Asia/Taipei")
    close = np.linspace(100, 120, n)
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": np.full(n, 1000)}, index=idx)


def test_drop_partial_today():
    df = yf_frame(5, "2026-12-11")
    out, dropped = hist.drop_partial_today(df, tpe(2026, 12, 11, 10, 0))
    assert dropped and len(out) == 4
    out, dropped = hist.drop_partial_today(df, tpe(2026, 12, 11, 15, 0))
    assert not dropped and len(out) == 5
    out, dropped = hist.drop_partial_today(df, tpe(2026, 12, 14, 10, 0))  # 最後一根不是今天
    assert not dropped


async def test_history_falls_back_to_otc_and_caches():
    calls = []

    def download(ticker, period):
        calls.append(ticker)
        return pd.DataFrame() if ticker.endswith(".TW") else yf_frame(30, "2026-12-10")

    client = hist.HistoryClient(download=download, now=lambda: tpe(2026, 12, 11, 10, 0))
    df, info = await client.get_daily("6488")
    assert info["ticker"] == "6488.TWO" and len(df) == 30
    await client.get_daily("6488")
    assert calls == ["6488.TW", "6488.TWO"]  # 第二次走快取


async def test_history_not_found():
    client = hist.HistoryClient(download=lambda t, p: pd.DataFrame())
    with pytest.raises(hist.HistoryError):
        await client.get_daily("9999")


def test_parse_daily_all_row():
    row = {"Date": "1151210", "Code": "2330", "Name": "台積電", "TradeVolume": "37535888",
           "TradeValue": "1", "OpeningPrice": "2100", "HighestPrice": "2110",
           "LowestPrice": "2090", "ClosingPrice": "2110", "Change": "-5.0000", "Transaction": "9"}
    r = hist.parse_daily_all_row(row)
    assert r["date"] == "2026-12-10" and r["close"] == 2110.0 and r["volume_shares"] == 37535888


# ---------------------------------------------------------------------------
# MCP Server（以 fastmcp 的記憶體內 Client 呼叫工具）
# ---------------------------------------------------------------------------

def make_service(mis=None, download=None, daily_rows=None):
    clock = FakeClock()
    fetch = mis if mis is not None else FakeFetch(mis_response(mis_item()))
    return TwStockService(
        quotes=make_client(fetch, clock),
        history=hist.HistoryClient(download=download or (lambda t, p: yf_frame(120, "2026-12-10")),
                                   now=lambda: tpe(2026, 12, 11, 10, 0)),
        daily=hist.TwseDailyClient(FakeFetch(daily_rows or [])),
        calendar=mh.HolidayCalendar(FakeFetch([]), clock=clock),
    )


async def call(service, tool, args=None):
    async with Client(create_server(service)) as c:
        return (await c.call_tool(tool, args or {})).data


async def test_server_lists_tools():
    async with Client(create_server(make_service())) as c:
        names = {t.name for t in await c.list_tools()}
    assert names == {"market_status", "get_quote", "get_quotes", "get_kline",
                     "get_indicators", "get_daily_summary"}


async def test_tool_get_quote():
    r = await call(make_service(), "get_quote", {"symbol": "2330"})
    assert r["ok"] and r["quote"]["price"] == 2010.0
    assert "market_message" in r


async def test_tool_get_quote_failure_suggests_replay():
    r = await call(make_service(mis=FakeFetch(TimeoutError("timeout"))), "get_quote", {"symbol": "2330"})
    assert r["ok"] is False and "replay" in r["suggestion"]


async def test_tool_get_quote_bad_symbol():
    r = await call(make_service(), "get_quote", {"symbol": "abc"})
    assert r["ok"] is False and "代號" in r["error"]


async def test_tool_get_quote_not_found():
    r = await call(make_service(mis=FakeFetch(mis_response())), "get_quote", {"symbol": "9999"})
    assert r["ok"] is False


async def test_tool_get_kline():
    r = await call(make_service(), "get_kline", {"symbol": "2330", "days": 10})
    assert r["ok"] and len(r["bars"]) == 10 and r["bars"][-1]["date"] == "2026-12-10"


async def test_tool_get_kline_invalid_days():
    r = await call(make_service(), "get_kline", {"symbol": "2330", "days": 0})
    assert r["ok"] is False


async def test_tool_get_indicators():
    r = await call(make_service(), "get_indicators", {"symbol": "2330"})
    assert r["ok"] and r["indicators"]["ma"]["ma60"] is not None
    assert r["excluded_partial_today"] is False


async def test_tool_get_indicators_excludes_partial_today():
    svc = make_service(download=lambda t, p: yf_frame(120, "2026-12-11"))
    r = await call(svc, "get_indicators", {"symbol": "2330"})
    assert r["excluded_partial_today"] is True
    assert r["indicators"]["date"] == "2026-12-10"
    assert "尚未收盤" in r["note"]


async def test_tool_get_indicators_history_failure():
    svc = make_service(download=lambda t, p: pd.DataFrame())
    r = await call(svc, "get_indicators", {"symbol": "2330"})
    assert r["ok"] is False and "replay" in r["suggestion"]


async def test_tool_daily_summary():
    rows = [{"Date": "1151210", "Code": "2330", "Name": "台積電", "ClosingPrice": "2110"}]
    r = await call(make_service(daily_rows=rows), "get_daily_summary", {"symbol": "2330"})
    assert r["ok"] and r["summary"]["close"] == 2110.0
    r = await call(make_service(daily_rows=rows), "get_daily_summary", {"symbol": "6488"})
    assert r["ok"] is False


async def test_tool_market_status():
    r = await call(make_service(), "market_status")
    assert r["ok"] and "reason" in r
