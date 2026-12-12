"""自動模式、選股、新聞快取的測試（假 LLM、假行情，不呼叫 API）。"""

import dataclasses
import json
from datetime import timedelta

import pytest

import config
from agents import stock_picker
from agents.autopilot import Autopilot, AutopilotStore, RoundResult
from agents.news_cache import NewsCache
from agents.usage import UsageLedger, set_ledger
from agents.workflow import TradingWorkflow
from tests.fakes import ScriptedChatClient, reply
from tests.test_paper_account import NOW, Clock, FakePrices
from tests.test_workflow import NEWS_NEUTRAL, FakeAgents, make_svc
from tools import screener
from tools.cost import Prices, Usage
from ui import formatting as f

BULL = {"close": 39.1, "change_pct": 1.2, "rsi14": 58.0, "volume_ratio_vs_ma5": 1.3,
        "signals": {"close_above_ma20": True, "ma5_above_ma20": True, "kd_golden_cross": True,
                    "rsi_overbought": False}}
BEAR = {"close": 100.0, "change_pct": -2.0, "rsi14": 75.0, "volume_ratio_vs_ma5": 0.8,
        "signals": {"close_above_ma20": False, "kd_death_cross": True, "rsi_overbought": True}}


# ---------------------------------------------------------------------------
# 選股篩選（純 Python）
# ---------------------------------------------------------------------------

def test_universe_filters_and_sorts_by_trade_value():
    rows = [
        {"symbol": "2330", "name": "台積電", "close": 1000, "trade_value": 9e10},
        {"symbol": "0050", "name": "元大台灣50", "close": 200, "trade_value": 8e10},     # ETF 排除
        {"symbol": "2884", "name": "玉山金", "close": 39, "trade_value": 3e9},
        {"symbol": "030001", "name": "權證", "close": 1.5, "trade_value": 5e9},          # 權證排除
        {"symbol": "1234", "name": "低價股", "close": 5, "trade_value": 9e9},            # 低於 10 元排除
        {"symbol": "2317", "name": "鴻海", "close": 200, "trade_value": 4e10},
    ]
    out = screener.universe_from_daily(rows, top_n=2)
    assert [r["symbol"] for r in out] == ["2330", "2317"]


def test_score_and_candidate_rows():
    assert screener.score_snapshot(BULL) == 3 and screener.score_snapshot(BEAR) == -2
    held = screener.candidate_row("2330", "台積電", BEAR, ["持股"],
                                  {"shares": 1000, "avg_cost": 98, "pnl_pct": 2.0})
    new = screener.candidate_row("2884", "玉山金", BULL, ["觀察清單"])
    missing = screener.candidate_row("9999", None, None, ["觀察清單"])
    assert held["holding"]["pnl_pct"] == 2.0 and "kd_death_cross" in held["signals"]
    assert missing["note"] == "無法取得技術指標"
    assert [r["symbol"] for r in screener.sort_candidates([new, missing, held])] == ["2330", "2884", "9999"]


def test_validate_picks_guardrails():
    cands = [{"symbol": "2330"}, {"symbol": "2884"}, {"symbol": "2317"}]
    picks = stock_picker.PickList(note="n", picks=[
        stock_picker.Pick(symbol="2330.TW", reason="a"), stock_picker.Pick(symbol="2330", reason="重複"),
        stock_picker.Pick(symbol="9999", reason="不在候選表"), stock_picker.Pick(symbol="2884", reason="b"),
        stock_picker.Pick(symbol="2317", reason="超過上限")])
    out = stock_picker.validate_picks(picks, cands, max_picks=2)
    assert [p.symbol for p in out] == ["2330", "2884"]
    assert stock_picker.validate_picks(None, cands, 3) == []


def test_picker_prompt_contains_preferences_and_table():
    p = stock_picker.build_prompt([{"symbol": "2884", "score": 3}], "不要碰航運", "即時模式")
    assert "不要碰航運" in p and '"symbol": "2884"' in p
    assert "未設定" in stock_picker.build_prompt([], None, "x")


# ---------------------------------------------------------------------------
# 新聞快取
# ---------------------------------------------------------------------------

def test_news_cache_per_day(tmp_path):
    c = NewsCache(tmp_path / "n.json")
    d1, d2 = NOW.date(), NOW.date() + timedelta(days=1)
    c.put("2884", "新聞面結論：中性", d1)
    assert c.get("2884", d1) == "新聞面結論：中性" and c.get("2884", d2) is None
    assert NewsCache(tmp_path / "n.json", enabled=False).get("2884", d1) is None


async def test_workflow_reuses_news_cache(tmp_path, isolated_news_cache):
    svc = make_svc(tmp_path)
    first = FakeAgents(svc, action="hold")
    r1 = await TradingWorkflow(svc, first, require_confirmation=False).run("2884")
    second = FakeAgents(svc, action="hold")
    r2 = await TradingWorkflow(svc, second, require_confirmation=False).run("2884")
    assert "news" in first.created and "news" not in second.created        # 第二次不再搜尋
    assert not r1.news_cached and r2.news_cached and r2.news_verdict == "中性"


async def test_undetermined_news_is_not_cached(tmp_path, isolated_news_cache):
    svc = make_svc(tmp_path)
    await TradingWorkflow(svc, FakeAgents(svc, action="hold", news="查不到新聞"),
                          require_confirmation=False).run("2884")
    assert isolated_news_cache.get("2884") is None


# ---------------------------------------------------------------------------
# 自動模式
# ---------------------------------------------------------------------------

class FakeDaily:
    def __init__(self, rows):
        self.rows = rows

    async def all_rows(self):
        return self.rows


class FakeQuotes:
    def __init__(self, moves=None, error=None):
        self.moves = moves or {}          # 代號 → 漲跌幅
        self.error = error
        self.batches = []

    async def get_quotes(self, codes):
        assert len(codes) <= 20                       # 和即時報價一樣，一次最多 20 檔
        self.batches.append(list(codes))
        if self.error:
            raise self.error
        return {c: {"symbol": c, "name": f"股{c}", "change_pct": self.moves[c]} for c in codes if c in self.moves}


class FakeMarket:
    def __init__(self, is_open=True, snapshots=None, rows=None, moves=None, quote_error=None):
        self.is_open = is_open
        self.snapshots = snapshots or {}
        self.daily = FakeDaily(rows or [])
        self.quotes = FakeQuotes(moves, quote_error)
        self.indicator_calls = []

    async def market_status(self):
        return {"is_open": self.is_open, "reason": "open" if self.is_open else "after_close",
                "message": "交易時段中。" if self.is_open else "已收盤（13:30 收盤）"}

    async def get_indicators(self, code):
        self.indicator_calls.append(code)
        snap = self.snapshots.get(code)
        return {"ok": True, "indicators": snap} if snap else {"ok": False, "error": "查無資料"}


def picker_reply(*symbols, note="依偏好挑選"):
    return reply(json.dumps({"picks": [{"symbol": s, "reason": f"{s} 技術面分數高"} for s in symbols],
                             "note": note}, ensure_ascii=False))


def make_pilot(tmp_path, svc=None, market=None, picks=("2884",), action="buy", themes=None, **settings_kw):
    svc = svc or make_svc(tmp_path, FakePrices({"2884": 39.1, "2330": 100.0}))
    market = market or FakeMarket(snapshots={"2884": BULL, "2330": BEAR})
    kw = dict(watchlist_symbols=("2884", "2330"), replay_symbols=("2884", "2330"), auto_screen_top_n=0,
              auto_max_picks=3, auto_daily_budget_usd=1.5, auto_cooldown_min=120, auto_top_themes=2,
              auto_theme_members=2)
    kw.update(settings_kw)
    s = dataclasses.replace(config.settings, **kw)
    agents_log = []

    def workflow():
        agents = FakeAgents(svc, action=action)
        agents_log.append(agents)
        return TradingWorkflow(svc, agents, require_confirmation=False)

    picker_client = ScriptedChatClient([picker_reply(*picks)])
    pilot = Autopilot(svc, market, AutopilotStore(tmp_path / "autopilot"), s, workflow_factory=workflow,
                      picker_factory=lambda: stock_picker.create_picker_agent(client=picker_client),
                      now=Clock(), themes=themes if themes is not None else {})
    return pilot, svc, market, agents_log, picker_client


async def test_round_picks_and_trades_with_preferences(tmp_path):
    pilot, svc, market, agents_log, picker_client = make_pilot(tmp_path)
    pilot.store.set_preferences("偏好金融股，保守一點")
    res = await pilot.run_round()

    assert res.skipped is None and res.candidates == 2
    assert [a["symbol"] for a in res.analyses] == ["2884"] and res.analyses[0]["outcome"] == "filled"
    assert svc.store.load()["positions"]["2884"]["shares"] > 0
    # 選股 Agent 收到偏好與 Python 算好的候選表
    prompt = " ".join(m.text for m in picker_client.requests[0])
    assert "偏好金融股" in prompt and '"score": 3' in prompt
    # 紀錄檔與用量
    assert pilot.store.log_entries()[-1]["analyses"][0]["symbol"] == "2884"
    assert res.cost_usd > 0                                          # 選股 Agent 的用量有記到
    assert "2884" in res.summary_md() and "已成交" in res.summary_md()


async def test_picker_cannot_pick_outside_candidates(tmp_path):
    pilot, svc, *_ = make_pilot(tmp_path, picks=("9999", "2884"))
    res = await pilot.run_round()
    assert [p["symbol"] for p in res.picks] == ["2884"]


async def test_round_skips_when_market_closed(tmp_path):
    pilot, svc, market, agents_log, picker_client = make_pilot(tmp_path, market=FakeMarket(is_open=False))
    res = await pilot.run_round()
    assert res.skipped.startswith("已收盤") and picker_client.requests == [] and agents_log == []


async def test_round_skips_when_daily_budget_used(tmp_path):
    ledger = UsageLedger(tmp_path / "u.csv", budget_limit_usd=90, prices=Prices())
    ledger.record("x", "m", Usage(input_tokens=10_000_000))          # 今天已花 $2.5
    set_ledger(ledger)
    pilot, svc, market, agents_log, picker_client = make_pilot(tmp_path)
    res = await pilot.run_round()
    assert "每日花費上限" in res.skipped and agents_log == []


async def test_stop_loss_exit_happens_before_picking(tmp_path):
    prices = FakePrices({"2884": 39.1, "2330": 100.0})
    svc = make_svc(tmp_path, prices)
    pilot, svc, market, agents_log, _ = make_pilot(tmp_path, svc=svc)
    await pilot.run_round()                                           # 先買進 2884
    prices.prices["2884"] = 30.0                                       # 跌超過 8% → 停損
    pilot.now = Clock(NOW + timedelta(hours=1))
    pilot._picker_factory = lambda: stock_picker.create_picker_agent(
        client=ScriptedChatClient([picker_reply("2884")]))
    res = await pilot.run_round()
    assert res.exits[0]["exit_reason"] == "停損" and res.exits[0]["outcome"] == "filled"
    assert "decision" not in agents_log[-1].created or len(res.analyses) == 0
    assert "2884" not in svc.store.load()["positions"]
    assert [p["symbol"] for p in res.picks] == []                       # 剛出場的不會再被挑


async def test_take_profit_exit_only_in_autopilot(tmp_path):
    prices = FakePrices({"2884": 39.1, "2330": 100.0})
    svc = make_svc(tmp_path, prices)
    pilot, svc, *_ = make_pilot(tmp_path, svc=svc)
    await pilot.run_round()
    prices.prices["2884"] = 46.0                                       # 獲利超過 15%
    agents = FakeAgents(svc, action="hold")
    manual = await TradingWorkflow(svc, agents, require_confirmation=False).run("2884")
    assert manual.outcome == "hold" and "decision" in agents.created    # 手動分析交給協調者判斷
    pilot._picker_factory = lambda: stock_picker.create_picker_agent(client=ScriptedChatClient([picker_reply()]))
    res = await pilot.run_round()
    assert res.exits[0]["exit_reason"] == "停利" and "2884" not in svc.store.load()["positions"]


async def test_cooldown_skips_recently_analyzed_non_holdings(tmp_path):
    pilot, svc, market, agents_log, _ = make_pilot(tmp_path, action="hold")
    await pilot.run_round()                                            # 分析 2884（觀望，未持有）
    pilot._picker_factory = lambda: stock_picker.create_picker_agent(
        client=ScriptedChatClient([picker_reply("2884", "2330")]))
    pilot.now = Clock(NOW + timedelta(minutes=30))
    res = await pilot.run_round()
    assert res.candidates == 1 and [p["symbol"] for p in res.picks] == ["2330"]
    pilot.now = Clock(NOW + timedelta(hours=3))                        # 冷卻時間過後又可分析
    assert len(await pilot.build_candidates([], set())) == 2


async def test_snapshots_are_cached_per_day(tmp_path):
    pilot, svc, market, *_ = make_pilot(tmp_path)
    await pilot.build_candidates([], set())
    await pilot.build_candidates([], set())
    assert market.indicator_calls.count("2884") == 1


async def test_screened_universe_joins_candidates(tmp_path):
    rows = [{"symbol": "2317", "name": "鴻海", "close": 200, "trade_value": 4e10}]
    market = FakeMarket(snapshots={"2884": BULL, "2330": BEAR, "2317": BULL}, rows=rows)
    pilot, *_ = make_pilot(tmp_path, market=market, auto_screen_top_n=5)
    cands = await pilot.build_candidates([], set())
    row = next(c for c in cands if c["symbol"] == "2317")
    assert row["name"] == "鴻海" and row["sources"] == ["成交金額前段"]


async def test_daily_report(tmp_path):
    pilot, svc, *_ = make_pilot(tmp_path)
    pilot.store.set_preferences("保守")
    await pilot.run_round()
    path = await pilot.write_daily_report(NOW.date().isoformat())
    text = path.read_text(encoding="utf-8")
    assert path.name == "2026-12-14.md" and "保守" in text
    assert "| 10:00 | 2884" in text and "買進" in text and "共 1 輪" in text


def test_store_running_state(tmp_path):
    store = AutopilotStore(tmp_path)
    assert not store.is_running()
    store.update_state(enabled=True, heartbeat=NOW.isoformat())
    assert store.is_running(NOW + timedelta(seconds=30))
    assert not store.is_running(NOW + timedelta(minutes=5))             # 心跳過期 → 視為停止
    store.request_stop()
    assert not store.is_running(NOW)


def test_autopilot_formatting(tmp_path):
    entry = RoundResult(time="2026-12-14T10:00:00", mode="live", skipped="已收盤").to_dict()
    md = f.autopilot_md({"mode": "live", "status": "等待下一輪"}, True, "保守", [entry], config.settings)
    assert "🟢 執行中" in md and "保守" in md and "略過（已收盤）" in md
    assert f.autopilot_line({}, False) == "⚪ 自動模式：未執行"


def test_interval_is_clamped(monkeypatch):
    monkeypatch.setenv("AUTO_ANALYSIS_INTERVAL_MIN", "1")
    assert config.load_settings().auto_analysis_interval_min == 15
    monkeypatch.setenv("AUTO_ANALYSIS_INTERVAL_MIN", "999")
    assert config.load_settings().auto_analysis_interval_min == 60


# ---------------------------------------------------------------------------
# 強勢族群
# ---------------------------------------------------------------------------

from tools import themes as th  # noqa: E402

THEMES = {
    "記憶體": ["2408", "2344", "2337", "8299"],
    "航運": ["2603", "2609", "2615"],
    "金融": ["2884", "2881", "2882"],
    "電信": ["2412", "3045"],                    # 只有 2 檔，不列入排行
}
MOVES = {"2408": 4.0, "2344": 2.5, "2337": 9.5, "8299": -0.5,     # 記憶體：平均 +3.88%，2337 接近漲停（過熱）
         "2603": 6.0, "2609": 5.0, "2615": 4.0,                   # 航運：最強
         "2884": -1.0, "2881": 0.5, "2882": -0.8,                 # 金融：偏弱
         "2412": 1.0, "3045": 2.0}


def test_theme_strength_ranking():
    ranking = th.theme_strength(THEMES, {c: {"change_pct": v, "name": c} for c, v in MOVES.items()})
    assert [t["theme"] for t in ranking] == ["航運", "記憶體", "金融"]          # 電信成員太少
    mem = ranking[1]
    assert mem["avg_change_pct"] == 3.88 and mem["up_ratio"] == 0.75 and mem["strong_count"] == 2
    assert mem["score"] == round(3.875 + 0.25 * 2, 2)
    assert [m["symbol"] for m in mem["leaders"]][:2] == ["2337", "2408"]
    assert "記憶體：平均 +3.88%，上漲 3/4 檔" in th.ranking_md(ranking)


def test_theme_candidates_skip_overheated_and_weak_themes():
    ranking = th.theme_strength(THEMES, {c: {"change_pct": v, "name": c} for c, v in MOVES.items()})
    picked = th.theme_candidates(ranking, top_themes=3, per_theme=2)
    assert "2337" not in picked                                   # 漲 9.5% → 追高風險，跳過
    assert picked["2408"] == "強勢族群：記憶體" and picked["2344"] == "強勢族群：記憶體"
    assert not any(c in picked for c in ("2884", "2881", "2882"))  # 金融平均下跌，不算強勢
    weak = th.theme_candidates(ranking, top_themes=1, per_theme=1, include={"金融"})
    assert weak == {"2603": "強勢族群：航運", "2881": "偏好族群：金融"}


def test_preference_themes():
    assert th.preference_themes("偏好記憶體，不要碰航運", THEMES) == ({"記憶體"}, {"航運"})
    assert th.preference_themes("避開金融和航運，保守一點", THEMES) == (set(), {"金融", "航運"})
    assert th.preference_themes("", THEMES) == (set(), set())


def test_load_themes(tmp_path):
    assert th.load_themes(tmp_path / "none.json") == {}
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    assert th.load_themes(tmp_path / "bad.json") == {}
    assert th.all_members({"a": ["1", "2"], "b": ["2", "3"]}) == ["1", "2", "3"]
    assert th.themes_of("2", {"a": ["1", "2"], "b": ["2", "3"]}) == ["a", "b"]


def test_shipped_themes_file_is_valid():
    themes = th.load_themes(config.THEMES_PATH)
    assert {"記憶體", "被動元件"} <= set(themes)
    for name, codes in themes.items():
        assert len(codes) >= 3, name
        assert all(c.isdigit() and len(c) == 4 for c in codes), name


def test_default_download_includes_theme_members(monkeypatch, tmp_path):
    from mcp_servers.twstock_data import replay

    (tmp_path / "t.json").write_text(json.dumps({"themes": {"x": ["2408", "2330"]}}), encoding="utf-8")
    monkeypatch.setattr(config, "THEMES_PATH", tmp_path / "t.json")
    s = dataclasses.replace(config.settings, replay_symbols=("2330", "0050"), watchlist_symbols=("3008",))
    assert replay.default_download_symbols(s) == ["2330", "0050", "3008", "2408"]


def test_watchlist_setting(monkeypatch):
    monkeypatch.setenv("WATCHLIST", "")
    assert config.load_settings().watchlist == ()
    monkeypatch.setenv("WATCHLIST", "2330, 8299")
    assert config.load_settings().watchlist == ("2330", "8299")


async def test_round_uses_strong_themes_and_respects_banned_theme(tmp_path):
    snaps = {c: BULL for c in MOVES}
    market = FakeMarket(snapshots=snaps, moves=MOVES)
    prices = FakePrices({c: 50.0 for c in MOVES})
    pilot, svc, market, agents_log, picker_client = make_pilot(
        tmp_path, svc=make_svc(tmp_path, prices), market=market, themes=THEMES, picks=("2408",),
        watchlist_symbols=())
    pilot.store.set_preferences("偏好記憶體，不要碰航運")
    cands = await pilot.build_candidates([], set())             # 先看候選（跑完一輪後 2408 會進入冷卻）
    res = await pilot.run_round()

    codes = {c["symbol"] for c in cands}
    assert not codes & {"2603", "2609", "2615"}                   # 航運最強，但被偏好排除
    assert {"2408", "2344"} <= codes and "2337" not in codes      # 記憶體領漲股；過熱的跳過
    row = next(c for c in cands if c["symbol"] == "2408")
    assert row["themes"] == ["記憶體"] and row["sources"] == ["強勢族群：記憶體"] and row["overheated"] is False
    assert all(len(b) <= 20 for b in market.quotes.batches)

    assert [t["theme"] for t in res.themes][0] == "記憶體"         # 排行不含被排除的航運
    prompt = " ".join(m.text for m in picker_client.requests[0])
    assert "強勢族群排行" in prompt and "記憶體：平均" in prompt
    assert res.analyses[0]["symbol"] == "2408" and "強勢族群：記憶體" in res.summary_md()


async def test_falls_back_to_replay_symbols_when_theme_quotes_fail(tmp_path):
    market = FakeMarket(snapshots={"2884": BULL, "2330": BEAR}, quote_error=RuntimeError("連線失敗"))
    pilot, *_ = make_pilot(tmp_path, market=market, themes=THEMES, watchlist_symbols=())
    res = await pilot.run_round()
    assert "備用清單" in res.candidate_note and res.candidates == 2


def test_overheated_candidates_sort_last():
    rows = [{"symbol": "a", "score": 5, "overheated": True}, {"symbol": "b", "score": 1, "overheated": False}]
    assert [r["symbol"] for r in screener.sort_candidates(rows)] == ["b", "a"]


# ---------------------------------------------------------------------------
# 剔除買不起的股票、持股只在需要時重新分析
# ---------------------------------------------------------------------------

def test_affordable():
    assert screener.affordable(100.0, 1_000_000, 0.2, 1000)            # 一張 10 萬 ≤ 20 萬
    assert not screener.affordable(254.5, 1_000_000, 0.2, 1000)        # 一張 25.45 萬 > 20 萬
    assert screener.affordable(4220.0, 1_000_000, 0.2, 1)              # 允許零股時買得起
    assert screener.affordable(None, 1_000_000, 0.2, 1000)             # 沒有價格不剔除


def test_holding_needs_review():
    def review(pnl, signals=(), hours=1.0):
        return screener.holding_needs_review(pnl, list(signals), 8.0, 15.0, hours, 72)

    assert review(1.0) is None                                         # 穩定 → 不用看
    assert "接近停損" in review(-4.5) and "接近停利" in review(8.0)
    assert "kd_death_cross" in review(1.0, ["kd_death_cross", "close_above_ma20"])
    assert review(1.0, hours=80) == "例行檢查" and review(1.0, hours=None) == "例行檢查"


async def test_unaffordable_candidates_are_skipped(tmp_path):
    market = FakeMarket(snapshots={"2884": BULL, "2330": {**BULL, "close": 254.5}})
    pilot, *_ = make_pilot(tmp_path, market=market)
    cands = await pilot.build_candidates([], set())
    assert [c["symbol"] for c in cands] == ["2884"]
    assert "一張超過單一個股上限" in pilot.last_candidate_note


async def test_stable_holding_is_not_reanalyzed_every_round(tmp_path):
    prices = FakePrices({"2884": 39.1, "2330": 100.0})
    svc = make_svc(tmp_path, prices)
    pilot, svc, market, agents_log, _ = make_pilot(tmp_path, svc=svc, watchlist_symbols=())
    await pilot.run_round()                                            # 買進 2884，並記錄分析時間
    assert "2884" in svc.store.load()["positions"]

    pilot.now = Clock(NOW + timedelta(hours=24))
    positions = (await svc.check_positions_risk())["positions"]
    cands = await pilot.build_candidates(positions, set())
    assert "2884" not in [c["symbol"] for c in cands]                  # 穩定持股 → 不列入
    assert "持股狀況穩定" in pilot.last_candidate_note

    market.snapshots["2884"] = {**BULL, "signals": {"kd_death_cross": True}}
    pilot._snapshots.clear()
    cands = {c["symbol"]: c for c in await pilot.build_candidates(positions, set())}   # 轉弱 → 重新分析
    assert "kd_death_cross" in cands["2884"]["review_reason"]

    market.snapshots["2884"] = BULL
    pilot._snapshots.clear()
    pilot.now = Clock(NOW + timedelta(hours=73))                         # 太久沒看 → 例行檢查
    cands = {c["symbol"]: c for c in await pilot.build_candidates(positions, set())}
    assert cands["2884"]["review_reason"] == "例行檢查"


# ---------------------------------------------------------------------------
# 停止時補寫當天報告
# ---------------------------------------------------------------------------

async def test_stop_writes_todays_report(tmp_path, monkeypatch):
    import agents.autopilot as ap

    pilot, svc, *_ = make_pilot(tmp_path)
    assert pilot.mode == "live"
    await pilot.run_round()                                            # 12/14 10:00 跑過一輪
    path = pilot.store.reports_dir("live") / "2026-12-14.md"

    monkeypatch.setattr(ap, "now_tpe", lambda: NOW.replace(hour=11))  # 盤中停止
    await pilot._final_report()
    assert path.exists() and [p["date"] for p in pilot.store.equity_curve("live")] == ["2026-12-14"]
    assert pilot.store.state().get("last_report_day") is None          # 收盤前的版本，13:35 仍會覆寫

    monkeypatch.setattr(ap, "now_tpe", lambda: NOW.replace(hour=13, minute=40))
    await pilot._final_report()
    assert pilot.store.state()["last_report_day"] == "2026-12-14"


async def test_stop_without_rounds_today_writes_nothing(tmp_path, monkeypatch):
    import agents.autopilot as ap

    pilot, *_ = make_pilot(tmp_path)
    monkeypatch.setattr(ap, "now_tpe", lambda: NOW)
    await pilot._final_report()
    assert not pilot.store.reports_dir("live").exists() or not list(pilot.store.reports_dir("live").glob("*.md"))


async def test_odd_lot_account_keeps_high_priced_candidates(tmp_path):
    from dataclasses import replace

    from tools.risk_rules import RiskRules

    market = FakeMarket(snapshots={"2884": BULL, "2330": {**BULL, "close": 254.5}})
    pilot, svc, *_ = make_pilot(tmp_path, market=market)
    svc.rules = replace(svc.rules, risk=replace(svc.rules.risk or RiskRules(), lot_size=1))
    cands = await pilot.build_candidates([], set())
    assert {c["symbol"] for c in cands} == {"2884", "2330"}            # 零股：高價股也買得起
