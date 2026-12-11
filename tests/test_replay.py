"""歷史回放模式的測試（用合成日 K，不連網路）。"""

from datetime import date, datetime

import pandas as pd
import pytest

import config
from agents import news_sentiment
from agents.workflow import TradingWorkflow
from mcp_servers.paper_account import account as acc
from mcp_servers.paper_account.server import PaperAccountService, ReplayPriceProvider
from mcp_servers.paper_account.store import AccountStore
from mcp_servers.twstock_data.history import HistoryError
from mcp_servers.twstock_data.market_hours import TPE
from mcp_servers.twstock_data.realtime import QuoteError
from mcp_servers.twstock_data.replay import (
    REPLAY_PRICE_SOURCE,
    ReplayData,
    ReplayDataError,
    ReplayHistoryClient,
    ReplayQuoteClient,
    download,
)
from mcp_servers.twstock_data.server import TwStockService
from tests.test_workflow import FakeAgents
from ui import formatting as f

N = 100
DAYS = pd.bdate_range("2026-06-01", periods=N)       # 平日當作交易日


def bars(start_price=50.0, step=0.5, days=DAYS):
    close = [start_price + i * step for i in range(len(days))]
    return pd.DataFrame({"Open": close, "High": [c + 1 for c in close], "Low": [c - 1 for c in close],
                         "Close": close, "Volume": [2_000_000] * len(days)}, index=days)


@pytest.fixture
def data(tmp_path):
    d = ReplayData(tmp_path / "replay")
    d.save_bars("2884", bars(), "玉山金", "2884.TW")
    d.save_bars("6488", bars(500, -1, DAYS[:-5]), "環球晶", "6488.TWO")   # 最後 5 天沒有資料
    return d


# ---------------------------------------------------------------------------
# 資料與時鐘
# ---------------------------------------------------------------------------

def test_trading_days_and_default_date(data):
    days = data.trading_days()
    assert len(days) == N and days[0] == DAYS[0].date()
    # 預設停在最後一天往前 20 個交易日，保留可推進的空間
    assert data.current_date() == days[-21]
    assert data.status()["days_remaining"] == 20
    assert data.symbols() == ["2884", "6488"]


def test_set_date_snaps_to_previous_trading_day(data):
    saturday = date(2026, 7, 4)
    assert data.set_date(saturday) == date(2026, 7, 3)
    assert data.current_date() == date(2026, 7, 3)
    with pytest.raises(ReplayDataError):
        data.set_date(date(2020, 1, 1))


def test_advance_and_clamp(data):
    data.set_date(DAYS[10].date())
    assert data.advance() == DAYS[11].date()
    assert data.advance(3) == DAYS[14].date()
    assert data.advance(1000) == DAYS[-1].date()        # 到最後一天就停住


def test_clock_shared_between_instances(data):
    """回放日存在檔案中，另一個 process（另一個實例）也讀得到。"""
    data.set_date(DAYS[30].date())
    other = ReplayData(data.dir)
    assert other.current_date() == DAYS[30].date()


def test_now_uses_replay_date_with_real_time(data):
    data.set_date(DAYS[30].date())
    now = data.now(lambda: datetime(2026, 12, 12, 10, 15, tzinfo=TPE))
    assert now.date() == DAYS[30].date() and now.hour == 10 and now.minute == 15


def test_no_data_errors(tmp_path):
    empty = ReplayData(tmp_path / "none")
    with pytest.raises(ReplayDataError, match="download"):
        empty.trading_days()
    with pytest.raises(ReplayDataError, match="download 2330"):
        empty.bars("2330")


# ---------------------------------------------------------------------------
# 報價與日 K
# ---------------------------------------------------------------------------

async def test_quote_is_replay_day_close(data):
    data.set_date(DAYS[40].date())
    q = (await ReplayQuoteClient(data).get_quotes(["2884"]))["2884"]
    assert q["price"] == 70.0 and q["price_source"] == REPLAY_PRICE_SOURCE
    assert q["prev_close"] == 69.5 and q["change"] == 0.5 and q["change_pct"] == 0.72
    assert q["name"] == "玉山金" and q["market"] == "tse" and q["volume_lots"] == 2000
    assert q["quote_time"] == f"{DAYS[40].date()} 13:30:00"


async def test_quote_missing(data):
    client = ReplayQuoteClient(data)
    with pytest.raises(QuoteError):
        await client.get_quotes(["2330"])                 # 沒下載
    data.set_date(DAYS[-1].date())
    with pytest.raises(QuoteError, match="沒有交易資料"):
        await client.get_quotes(["6488"])                 # 當天沒資料
    assert list(await client.get_quotes(["2884", "6488"])) == ["2884"]   # 多檔時略過缺的


async def test_history_has_no_lookahead(data):
    data.set_date(DAYS[60].date())
    df, info = await ReplayHistoryClient(data).get_daily("2884")
    assert df.index[-1].date() == DAYS[60].date() and len(df) == 61
    assert info["replay_date"] == DAYS[60].date().isoformat()
    with pytest.raises(HistoryError):
        await ReplayHistoryClient(data).get_daily("2330")


async def test_twstock_service_in_replay(data):
    data.set_date(DAYS[80].date())
    svc = TwStockService.replay_mode(data)
    status = await svc.market_status()
    assert status["is_open"] and status["reason"] == "replay" and str(DAYS[80].date()) in status["message"]
    quote = await svc.get_quote("2884")
    assert quote["ok"] and quote["market_open"] and quote["quote"]["price"] == 90.0
    ind = await svc.get_indicators("2884")
    assert ind["ok"] and ind["indicators"]["close"] == 90.0 and "回放日" in ind["note"]
    summary = await svc.get_daily_summary("2884")
    assert summary["ok"] and summary["summary"]["close"] == 90.0


# ---------------------------------------------------------------------------
# 模擬帳戶
# ---------------------------------------------------------------------------

def replay_account(tmp_path, data):
    store = AccountStore(tmp_path / "acct_replay.json", 1_000_000)
    return PaperAccountService(store, ReplayPriceProvider(data), acc.AccountRules(), now=data.now)


async def test_replay_order_fills_at_close_and_tracks_date(tmp_path, data):
    data.set_date(DAYS[40].date())
    svc = replay_account(tmp_path, data)
    risk = await svc.check_order_risk("2884", "buy", 1000)
    assert risk["passed"]
    order = await svc.place_order("2884", "buy", 1000, "偏多", "中性", risk["approval_id"])
    assert order["status"] == "filled" and order["order"]["fill"]["price"] == 70.0
    saved = svc.store.load()["orders"][-1]
    assert saved["mode"] == "replay" and saved["time"].startswith(str(DAYS[40].date()))

    # 推進 10 天：持股以新的收盤價計算損益
    data.advance(10)
    acct = await svc.get_account()
    assert acct["positions"][0]["price"] == 75.0 and acct["unrealized_pnl_net"] > 0


async def test_approval_expires_after_advancing_day(tmp_path, data):
    data.set_date(DAYS[40].date())
    svc = replay_account(tmp_path, data)
    risk = await svc.check_order_risk("2884", "buy", 1000)
    data.advance(1)
    order = await svc.place_order("2884", "buy", 1000, "偏多", "中性", risk["approval_id"])
    assert order["status"] == "rejected" and "過期" in order["error"]


def test_replay_account_path_is_separate():
    assert config.account_path("replay").name == config.ACCOUNT_PATH.stem + "_replay.json"
    assert config.account_path("live") == config.ACCOUNT_PATH


# ---------------------------------------------------------------------------
# 下載（假的下載函數）
# ---------------------------------------------------------------------------

def test_download_falls_back_to_otc(tmp_path):
    d = ReplayData(tmp_path / "dl")
    calls = []

    def fetch(ticker, start, end):
        calls.append(ticker)
        if ticker == "6488.TW":
            return pd.DataFrame()
        if ticker.startswith("9999"):
            raise ConnectionError("斷線")
        return bars(days=DAYS[:10])

    res = download(d, ["6488", "9999"], date(2026, 6, 1), date(2026, 6, 30), fetch=fetch, names={"6488": "環球晶"})
    assert calls[:2] == ["6488.TW", "6488.TWO"]
    assert "6488.TWO 10 根日 K" == res["6488"] and res["9999"].startswith("失敗")
    assert d.meta()["6488"] == {"name": "環球晶", "ticker": "6488.TWO"}
    assert len(d.bars("6488")) == 10


# ---------------------------------------------------------------------------
# Agent 與介面
# ---------------------------------------------------------------------------

def test_news_agent_replay_note():
    from tests.fakes import ScriptedChatClient

    agent = news_sentiment.create_news_agent(client=ScriptedChatClient([]), tools=[{"type": "web_search"}],
                                             skills=False, as_of=date(2026, 11, 20))
    assert "2026-11-20 之後發布的新聞一律不得使用" in agent.default_options["instructions"]
    assert "2026-11-20（含）之前 7 天" in news_sentiment.build_prompt("2884", "玉山金", date(2026, 11, 20))
    assert "近 7 天" in news_sentiment.build_prompt("2884")


def test_workflow_reports_replay_date(tmp_path, data):
    data.set_date(DAYS[50].date())
    svc = replay_account(tmp_path, data)
    assert TradingWorkflow(svc, FakeAgents(svc)).replay_date() == DAYS[50].date()


def test_replay_formatting(data):
    md = f.replay_status_md(data.status())
    assert "回放日" in md and "2884、6488" in md and "還可往後推進 20 個交易日" in md
    assert "download" in f.replay_status_md(None, "尚未下載")
    status = {"ok": False, "is_open": False, "message": "尚未下載任何回放資料，請先執行：python -m x.replay download"}
    assert "replay download" in f.market_status_md({**status, "ok": True}, "replay")
