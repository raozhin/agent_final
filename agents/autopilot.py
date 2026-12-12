"""自動模式（autopilot）：依使用者偏好，定時自動選股、分析、模擬下單。

每一輪：
1. 預算檢查（總預算、即時模式每日上限；回放有單次執行上限）
2. 持股巡檢：觸發停損或停利 → 由程式直接提出賣出（仍經過風控與交易執行 Agent）
3. 候選股：持股 ＋ 觀察清單 ＋ 盤後成交金額前 N 檔（即時模式），技術指標與分數由 Python 計算
4. 選股 Agent 依使用者偏好挑出最多 AUTO_MAX_PICKS 檔
5. 每檔跑原本的完整交易流程（技術 ∥ 新聞 → 決策 → 股數 → 風控否決權 → 下單），不需人工確認
6. 紀錄寫入 data/autopilot/log.jsonl；收盤後（回放：每個回放日）產生 data/reports/ 每日報告

執行方式（獨立程式，關掉瀏覽器也不會停；Chainlit 介面可開始／停止）：
    python -m agents.autopilot run                 # 即時模式：盤中每 N 分鐘一輪
    python -m agents.autopilot replay --days 20    # 回放模式：每輪推進一個交易日
    python -m agents.autopilot once                # 只跑一輪（測試用）
    python -m agents.autopilot prefs "偏好半導體，保守一點"
    python -m agents.autopilot status | stop | report [YYYY-MM-DD]
    python -m agents.autopilot summary [--replay]  # 試跑成績摘要
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from agents import stock_picker
from agents.usage import BudgetExceededError, get_ledger
from mcp_servers.filelock import exclusive_lock
from mcp_servers.twstock_data.market_hours import now_tpe
from tools import screener
from tools import performance as performance_mod
from tools import themes as themes_mod

logger = logging.getLogger("autopilot")

TICK_SECONDS = 30          # 主迴圈每隔多久檢查一次（停止指令、是否該跑下一輪）
HEARTBEAT_STALE_SEC = 120  # 超過這麼久沒有心跳，視為已停止
REPORT_AFTER = (13, 35)    # 即時模式：收盤後幾點產生每日報告


# ---------------------------------------------------------------------------
# 狀態檔（介面與自動模式程式共用）
# ---------------------------------------------------------------------------

class AutopilotStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    @classmethod
    def default(cls) -> "AutopilotStore":
        from config import DATA_DIR

        # AUTOPILOT_DIR：測試時改到暫存資料夾，不動到正式紀錄
        return cls(Path(os.getenv("AUTOPILOT_DIR") or DATA_DIR / "autopilot"))

    # ---- 路徑 ----
    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    @property
    def prefs_path(self) -> Path:
        return self.root / "preferences.json"

    @property
    def log_path(self) -> Path:
        return self.root / "log.jsonl"

    @property
    def equity_path(self) -> Path:
        return self.root / "equity.jsonl"

    @property
    def process_log_path(self) -> Path:
        return self.root / "autopilot.log"

    def reports_dir(self, mode: str) -> Path:
        base = self.root.parent / "reports"
        return base / "replay" if mode == "replay" else base

    def _lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        return exclusive_lock(self.root / ".lock")

    # ---- 狀態 ----
    def state(self) -> dict:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def update_state(self, **changes) -> dict:
        with self._lock():
            st = self.state()
            st.update(changes)
            self.state_path.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
            return st

    def is_running(self, now: datetime | None = None) -> bool:
        st = self.state()
        if not st.get("enabled") or not st.get("heartbeat"):
            return False
        beat = datetime.fromisoformat(st["heartbeat"])
        return ((now or now_tpe()) - beat).total_seconds() < HEARTBEAT_STALE_SEC

    def request_stop(self) -> None:
        self.update_state(enabled=False, status="停止中…")

    # ---- 使用者偏好 ----
    def preferences(self) -> str:
        try:
            return json.loads(self.prefs_path.read_text(encoding="utf-8")).get("text", "")
        except (OSError, ValueError):
            return ""

    def set_preferences(self, text: str) -> None:
        with self._lock():
            self.prefs_path.write_text(json.dumps(
                {"text": text.strip(), "updated_at": now_tpe().isoformat(timespec="seconds")},
                ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 每輪紀錄 ----
    def append_log(self, entry: dict) -> None:
        with self._lock():
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def log_entries(self, limit: int | None = None, day: str | None = None, mode: str | None = None) -> list[dict]:
        if not self.log_path.exists():
            return []
        out = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if day and not e.get("time", "").startswith(day):
                continue
            if mode and e.get("mode") != mode:
                continue
            out.append(e)
        return out[-limit:] if limit else out

    # ---- 權益曲線（每天收盤後一筆，用來算報酬率與最大回撤） ----
    def record_equity(self, mode: str, day: str, acct: dict) -> None:
        with self._lock():
            curve = [p for p in self._read_equity() if not (p["mode"] == mode and p["date"] == day)]
            curve.append({"mode": mode, "date": day, "equity": acct.get("equity"), "cash": acct.get("cash"),
                          "market_value": acct.get("market_value")})
            curve.sort(key=lambda p: (p["mode"], p["date"]))
            self.equity_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in curve),
                                        encoding="utf-8")

    def _read_equity(self) -> list[dict]:
        if not self.equity_path.exists():
            return []
        out = []
        for line in self.equity_path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def equity_curve(self, mode: str) -> list[dict]:
        return [p for p in self._read_equity() if p["mode"] == mode and p.get("equity") is not None]

    def last_analyzed(self, mode: str) -> dict[str, datetime]:
        """各股票最近一次被完整分析的時間（冷卻時間用）。"""
        last: dict[str, datetime] = {}
        for e in self.log_entries(mode=mode):
            for a in e.get("analyses", []):
                last[a["symbol"]] = datetime.fromisoformat(e["time"])
        return last


# ---------------------------------------------------------------------------
# 一輪
# ---------------------------------------------------------------------------

async def benchmark_closes(history, start: str, end: str, symbol: str = "0050") -> dict | None:
    """同期大盤對照：0050 在起訖日（或之前最近交易日）的收盤價。"""
    try:
        df, _ = await history.get_daily(symbol, period="1y")
    except Exception as exc:
        logger.warning("取得 %s 歷史資料失敗：%s", symbol, exc)
        return None
    closes = {str(ts)[:10]: float(c) for ts, c in df["close"].items()}

    def close_on(day: str) -> float | None:
        days = [d for d in closes if d <= day]
        return closes[max(days)] if days else None

    return {"symbol": symbol, "start_close": close_on(start), "end_close": close_on(end)}


async def compute_performance(account, store: "AutopilotStore", mode: str, history=None) -> dict:
    """試跑成績：帳戶、權益曲線、委託紀錄、自動模式紀錄 ＋ 同期 0050。"""
    acct = await account.get_account()
    curve = store.equity_curve(mode)
    bench = await benchmark_closes(history, curve[0]["date"], curve[-1]["date"]) if curve and history else None
    orders = [o for o in account.store.load()["orders"] if o.get("mode", mode) == mode]
    return performance_mod.summarize(acct, curve, orders, store.log_entries(mode=mode), bench)


@dataclass
class RoundResult:
    time: str
    mode: str
    skipped: str | None = None
    exits: list[dict] = field(default_factory=list)
    picks: list[dict] = field(default_factory=list)
    picker_note: str | None = None
    analyses: list[dict] = field(default_factory=list)
    candidates: int = 0
    cost_usd: float = 0.0
    themes: list[dict] = field(default_factory=list)   # 本輪強勢族群排行（前幾名）
    candidate_note: str | None = None                  # 候選來源的補充說明（例如改用備用清單）

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    def summary_md(self) -> str:
        head = f"**{self.time}**（{'回放' if self.mode == 'replay' else '即時'}）"
        if self.skipped:
            return f"{head}：略過（{self.skipped}）"
        lines = [f"{head}：候選 {self.candidates} 檔，估算花費 ${self.cost_usd:.4f}"]
        if self.themes:
            lines.append("- 強勢族群：" + "、".join(
                f"{t['theme']} {t['avg_change_pct']:+.2f}%（{round(t['up_ratio'] * t['members_quoted'])}/"
                f"{t['members_quoted']} 上漲）" for t in self.themes))
        if self.candidate_note:
            lines.append(f"- 候選說明：{self.candidate_note}")
        for x in self.exits:
            lines.append(f"- 🛑 {x['symbol']} {x.get('name') or ''} {x.get('exit_reason')}出場 → {x['outcome_label']}")
        if self.picker_note:
            lines.append(f"- 選股想法：{self.picker_note}")
        for a in self.analyses:
            d = a.get("decision") or {}
            lines.append(f"- {a['symbol']} {a.get('name') or ''}：{a['outcome_label']}"
                         f"（決策 {d.get('action', '—')}；{d.get('rationale', '')}）")
        if not self.exits and not self.analyses:
            lines.append("- 這一輪沒有挑到需要分析的股票")
        return "\n".join(lines)


def _compact(report) -> dict:
    """交易流程報告的精簡版（寫入紀錄檔）。"""
    return {
        "symbol": report.symbol, "name": report.name, "outcome": report.outcome,
        "outcome_label": report.outcome_label, "decision": report.decision,
        "technical": report.technical_verdict, "news": report.news_verdict, "news_cached": report.news_cached,
        "proposal": report.proposal, "approval_id": report.approval_id, "exit_reason": report.exit_reason,
        "notes": report.guardrail_notes, "tokens": report.total_tokens(), "cost_usd": report.cost_usd(),
    }


def cost_on(day: str) -> float:
    """某一天（真實日期）的模型花費合計，用於每日上限。"""
    return round(sum(float(r.get("cost_usd") or 0) for r in get_ledger().records()
                     if r.get("time", "").startswith(day)), 6)


class Autopilot:
    def __init__(self, account, market, store: AutopilotStore, settings=None,
                 workflow_factory: Callable[[], Any] | None = None,
                 picker_factory: Callable[[], Any] | None = None,
                 now: Callable[[], datetime] | None = None,
                 replay_data=None, themes: dict[str, list[str]] | None = None):
        from config import settings as default_settings

        self.account = account
        self.market = market
        self.store = store
        self.settings = settings or default_settings
        self.replay = replay_data
        self.mode = "replay" if replay_data is not None else "live"
        self.now = now or (replay_data.now if replay_data is not None else now_tpe)
        self._workflow_factory = workflow_factory
        self._picker_factory = picker_factory
        self._looping = False   # 由 run_live／run_replay 執行時，才會檢查使用者的停止指令
        self._snapshots: dict[tuple[str, str], dict | None] = {}   # (日期, 代號) → 指標（日 K 盤中不變，當天快取）
        self._names: dict[str, str] = {}
        self._themes = themes
        self.last_ranking: list[dict] = []
        self.last_candidate_note: str | None = None

    @classmethod
    def default(cls) -> "Autopilot":
        from config import settings
        from mcp_servers.paper_account.server import PaperAccountService
        from mcp_servers.twstock_data.server import TwStockService

        market = TwStockService.default()
        return cls(PaperAccountService.default(), market, AutopilotStore.default(), settings,
                   replay_data=market.replay)

    # ---- 元件 ----
    def workflow(self):
        if self._workflow_factory:
            return self._workflow_factory()
        from agents.workflow import AgentSet, TradingWorkflow

        return TradingWorkflow(self.account, AgentSet(), require_confirmation=False)

    def picker(self):
        if self._picker_factory:
            return self._picker_factory()
        return stock_picker.create_picker_agent(max_picks=self.settings.auto_max_picks)

    # ---- 候選股 ----
    async def _snapshot(self, code: str) -> dict | None:
        key = (self.now().date().isoformat(), code)
        if key not in self._snapshots:
            res = await self.market.get_indicators(code)
            self._snapshots[key] = res.get("indicators") if res.get("ok") else None
        return self._snapshots[key]

    @property
    def themes(self) -> dict[str, list[str]]:
        if self._themes is None:
            from config import THEMES_PATH

            self._themes = themes_mod.load_themes(THEMES_PATH)
        return self._themes

    async def _quotes_for(self, codes: list[str]) -> dict[str, dict]:
        """分批取得報價（即時報價每次最多 20 檔，限速由報價用戶端負責）；失敗的批次略過。"""
        out: dict[str, dict] = {}
        for i in range(0, len(codes), 20):
            try:
                out.update(await self.market.quotes.get_quotes(codes[i:i + 20]))
            except Exception as exc:
                logger.warning("取得族群報價失敗：%s", exc)
        for code, q in out.items():
            if q.get("name"):
                self._names.setdefault(code, q["name"])
        return out

    async def theme_ranking(self) -> list[dict]:
        """強勢族群排行（數字由 Python 計算）。"""
        if not self.themes:
            return []
        quotes = await self._quotes_for(themes_mod.all_members(self.themes))
        return themes_mod.theme_strength(self.themes, quotes)

    async def _screened(self) -> list[dict]:
        """（選填）即時模式：盤後資料成交金額前 N 檔。"""
        if self.mode == "replay" or self.settings.auto_screen_top_n <= 0:
            return []
        try:
            rows = await self.market.daily.all_rows()
        except Exception as exc:
            logger.warning("取得盤後資料失敗：%s", exc)
            return []
        return screener.universe_from_daily(rows, self.settings.auto_screen_top_n)

    def _name(self, code: str) -> str | None:
        if code in self._names:
            return self._names[code]
        if self.replay is not None:
            return self.replay.name_of(code)
        return None

    async def build_candidates(self, positions: list[dict], exclude: set[str]) -> list[dict]:
        """候選股 ＝ 持股 ＋ 強勢族群（與偏好指定族群）的領漲股 ＋ 自選清單 ＋（選填）成交金額前段。"""
        held = {p["symbol"]: p for p in positions}
        wanted, banned = themes_mod.preference_themes(self.store.preferences(), self.themes)
        ranking = await self.theme_ranking()
        self.last_ranking = [t for t in ranking if t["theme"] not in banned]
        self.last_candidate_note = None

        sources: dict[str, list[str]] = {}
        for code in held:
            sources.setdefault(code, []).append("持股")
        for code, label in themes_mod.theme_candidates(
                self.last_ranking, self.settings.auto_top_themes, self.settings.auto_theme_members, wanted).items():
            sources.setdefault(code, []).append(label)
        for code in self.settings.watchlist:
            sources.setdefault(code, []).append("自選清單")
        for r in await self._screened():
            self._names.setdefault(r["symbol"], r.get("name"))
            sources.setdefault(r["symbol"], []).append("成交金額前段")
        if not ranking and len(sources) == len(held):
            # 抓不到族群報價（或沒有族群設定）：暫時改用備用清單，避免整輪空轉
            self.last_candidate_note = "族群報價無法取得，暫時改用備用清單（REPLAY_SYMBOLS）"
            for code in self.settings.replay_symbols:
                sources.setdefault(code, []).append("備用清單")

        # 排除：剛出場的、偏好排除族群的成員（持股除外）、冷卻時間內分析過的未持有股票
        banned_codes = {c for t in banned for c in self.themes.get(t, [])}
        now = self.now()
        cooldown = timedelta(minutes=self.settings.auto_cooldown_min)
        last = self.store.last_analyzed(self.mode)
        recent = {c for c, t in last.items() if now - t < cooldown}
        equity, risk, lot = await self._sizing()

        rows, unaffordable, stable = [], [], []
        for code, src in sources.items():
            if code in exclude or (code not in held and (code in recent or code in banned_codes)):
                continue
            name = (held.get(code) or {}).get("name") or self._name(code)
            row = screener.candidate_row(code, name, await self._snapshot(code), src, held.get(code))
            if code in held:
                # 持股：只有接近停損停利、轉弱或太久沒看時才重新分析，避免每輪重複花錢
                hours = (now - last[code]).total_seconds() / 3600 if code in last else None
                why = screener.holding_needs_review(
                    held[code].get("pnl_pct"), row.get("signals", []), risk.stop_loss_pct,
                    risk.take_profit_pct, hours, self.settings.auto_holding_review_hours)
                if why is None:
                    stable.append(name or code)
                    continue
                row["review_reason"] = why
            elif not screener.affordable(row.get("close"), equity, risk.max_position_pct, lot):
                unaffordable.append(name or code)     # 一張超過單一個股上限，分析了也買不了
                continue
            row["themes"] = themes_mod.themes_of(code, self.themes)
            row["overheated"] = themes_mod.is_overheated(row)
            rows.append(row)
        notes = [self.last_candidate_note] if self.last_candidate_note else []
        if stable:
            notes.append(f"持股狀況穩定、本輪不重新分析：{'、'.join(stable)}")
        if unaffordable:
            notes.append(f"一張超過單一個股上限而略過：{'、'.join(unaffordable)}")
        self.last_candidate_note = "；".join(notes) or None
        return screener.sort_candidates(rows)

    async def _sizing(self) -> tuple[float, object, int]:
        """總資產與風控規則（剔除買不起的候選股用）；取不到時總資產回傳 0（不剔除）。"""
        from tools.risk_rules import RiskRules

        rules = getattr(self.account, "rules", None)
        risk = getattr(rules, "risk", None) or RiskRules()
        lot = risk.lot_size            # 實際交易單位：允許零股時為 1，否則 1000（與風控計算股數一致）
        try:
            acct = await self.account.get_account()
            equity = float(acct.get("equity") or 0) if acct.get("ok", True) else 0.0
        except Exception:
            equity = 0.0
        return equity, risk, lot

    # ---- 一輪 ----
    def _context(self) -> str:
        if self.mode == "replay":
            return f"回放模式：模擬 {self.now().date().isoformat()} 收盤時點。"
        return f"即時模式：現在時間 {self.now().strftime('%Y-%m-%d %H:%M')}。"

    def preference_note(self, reason: str | None = None) -> str:
        prefs = self.store.preferences()
        note = "本次由自動模式觸發。"
        if prefs:
            note += f"使用者投資偏好（只能讓決策更保守，不能放寬風控規則）：{prefs}"
        if reason:
            note += f"\n選股理由：{reason}"
        return note

    async def _skip_reason(self, max_cost: float | None, cost_start: float) -> str | None:
        ledger = get_ledger()
        if ledger.exceeded():
            return "模型總預算已用完"
        if max_cost is not None and ledger.total_cost() - cost_start >= max_cost:
            return f"已達本次執行花費上限 ${max_cost:.2f}"
        if self.mode == "live":
            today = now_tpe().date().isoformat()
            if cost_on(today) >= self.settings.auto_daily_budget_usd:
                return f"已達自動模式每日花費上限 ${self.settings.auto_daily_budget_usd:.2f}"
            status = await self.market.market_status()
            if not status.get("is_open"):
                return status.get("message") or "非交易時段"
        return None

    async def run_round(self, max_cost: float | None = None, cost_start: float | None = None) -> RoundResult:
        ledger = get_ledger()
        before = ledger.total_cost()
        cost_start = before if cost_start is None else cost_start
        result = RoundResult(time=self.now().isoformat(timespec="seconds"), mode=self.mode)
        try:
            result.skipped = await self._skip_reason(max_cost, cost_start)
            if result.skipped:
                return result

            # ---- 1. 持股巡檢：停損／停利由程式直接出場 ----
            checked = await self.account.check_positions_risk()
            positions = checked.get("positions", []) if checked.get("ok") else []
            exited: set[str] = set()
            for p in positions:
                if p["stop_loss_triggered"] or p["take_profit_triggered"]:
                    report = await self.workflow().run(p["symbol"], exit_on_take_profit=True)
                    result.exits.append(_compact(report))
                    exited.add(p["symbol"])
            positions = [p for p in positions if p["symbol"] not in exited]

            # ---- 2. 候選股與選股 Agent ----
            candidates = await self.build_candidates(positions, exited)
            result.candidates = len(candidates)
            result.candidate_note = self.last_candidate_note
            result.themes = [{k: t[k] for k in ("theme", "avg_change_pct", "up_ratio", "members_quoted", "score")}
                             for t in self.last_ranking[:self.settings.auto_top_themes]]
            if not candidates or await self._skip_reason(max_cost, cost_start):
                return result
            r = await self.picker().run(
                stock_picker.build_prompt(candidates, self.store.preferences(), self._context(),
                                          themes_mod.ranking_md(self.last_ranking)),
                options={"response_format": stock_picker.PickList})
            picks = r.value if isinstance(r.value, stock_picker.PickList) else \
                stock_picker.PickList.model_validate_json(r.text)
            valid = stock_picker.validate_picks(picks, candidates, self.settings.auto_max_picks)
            result.picker_note = picks.note
            result.picks = [p.model_dump() for p in valid]

            # ---- 3. 逐檔完整分析（每檔之前都再檢查預算） ----
            for p in valid:
                if self._looping and not self.store.state().get("enabled"):
                    result.skipped = "使用者已停止自動模式"
                    break
                reason = await self._skip_reason(max_cost, cost_start)
                if reason:
                    result.skipped = f"中途停止：{reason}"
                    break
                report = await self.workflow().run(p.symbol, user_note=self.preference_note(p.reason))
                result.analyses.append(_compact(report))
        except BudgetExceededError as exc:
            result.skipped = str(exc)
        except Exception as exc:   # 一輪失敗不能讓整個自動模式停掉
            logger.exception("自動模式這一輪失敗")
            result.skipped = f"錯誤：{type(exc).__name__}: {exc}"
        finally:
            result.cost_usd = round(ledger.total_cost() - before, 6)
            self.store.append_log(result.to_dict())
        return result

    # ---- 每日報告 ----
    async def write_daily_report(self, day: str | None = None) -> Path:
        from ui.formatting import account_panel_md

        day = day or self.now().date().isoformat()
        acct = await self.account.get_account()
        if acct.get("ok", True):
            self.store.record_equity(self.mode, day, acct)
        orders = [o for o in self.store_orders() if o["time"].startswith(day)]
        rounds = self.store.log_entries(day=day, mode=self.mode)
        lines = [f"# 自動模式每日報告 {day}（{'回放' if self.mode == 'replay' else '即時'}）", ""]
        prefs = self.store.preferences()
        lines += [f"**投資偏好**：{prefs or '（未設定）'}", "", account_panel_md(acct), "", "## 今日成交"]
        filled = [o for o in orders if o["status"] == "filled"]
        if filled:
            lines += ["| 時間 | 股票 | 買賣 | 股數 | 成交價 | 技術面依據 |", "|---|---|---|---:|---:|---|"]
            for o in filled:
                tech = (o["reasons"].get("technical") or "").replace("\n", " ").replace("|", "／")[:60]
                lines.append(f"| {o['time'][11:16]} | {o['symbol']} {o.get('name') or ''} | "
                             f"{'買進' if o['side'] == 'buy' else '賣出'} | {o['shares']:,} | "
                             f"{o['fill']['price']} | {tech} |")
        else:
            lines.append("今日沒有成交。")
        cost = sum(e.get("cost_usd", 0) for e in rounds)
        lines += ["", f"## 各輪紀錄（共 {len(rounds)} 輪，估算花費 ${cost:.4f}）"]
        lines += [RoundResult(**e).summary_md() for e in rounds] or ["今日沒有執行紀錄。"]
        path = self.store.reports_dir(self.mode) / f"{day}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    async def performance(self) -> dict:
        """試跑成績摘要（全部由 tools/performance.py 計算）。"""
        return await compute_performance(self.account, self.store, self.mode, self.market.history)

    async def write_summary(self) -> Path:
        s = await self.performance()
        path = self.store.reports_dir(self.mode) / "summary.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(performance_mod.summary_md(s, self.mode), encoding="utf-8")
        return path

    def store_orders(self) -> list[dict]:
        return self.account.store.load()["orders"]

    # ---- 迴圈 ----
    def _heartbeat(self, **extra) -> dict:
        return self.store.update_state(heartbeat=now_tpe().isoformat(timespec="seconds"), **extra)

    async def _sleep_until(self, seconds: float) -> bool:
        """分段睡眠並檢查停止指令；收到停止回傳 False。"""
        end = now_tpe() + timedelta(seconds=seconds)
        while now_tpe() < end:
            if not self.store.state().get("enabled"):
                return False
            self._heartbeat()
            await asyncio.sleep(min(TICK_SECONDS, max(0.0, (end - now_tpe()).total_seconds())))
        return bool(self.store.state().get("enabled"))

    async def run_live(self) -> None:
        interval = timedelta(minutes=self.settings.auto_analysis_interval_min)
        self._heartbeat(enabled=True, pid=os.getpid(), mode="live", status="執行中",
                        started_at=now_tpe().isoformat(timespec="seconds"))
        self._looping = True
        try:
            while self.store.state().get("enabled"):
                st = self.store.state()
                now = now_tpe()
                last = datetime.fromisoformat(st["last_round_at"]) if st.get("last_round_at") else None
                status = await self.market.market_status()
                if status.get("is_open") and (last is None or now - last >= interval):
                    self._heartbeat(status="執行一輪中")
                    res = await self.run_round()
                    self._heartbeat(status="等待下一輪", last_round_at=now.isoformat(timespec="seconds"),
                                    last_summary=res.summary_md())
                today = now.date().isoformat()
                if (status.get("reason") == "after_close" and (now.hour, now.minute) >= REPORT_AFTER
                        and st.get("last_report_day") != today and self.store.log_entries(day=today, mode="live")):
                    path = await self.write_daily_report(today)
                    self._heartbeat(last_report_day=today, last_report=str(path))
                if not status.get("is_open"):
                    self._heartbeat(status=f"等待開盤（{status.get('message', '')}）")
                if not await self._sleep_until(TICK_SECONDS):
                    break
        finally:
            await self._final_report()
            self.store.update_state(enabled=False, pid=None, status="已停止")

    async def _final_report(self) -> None:
        """停止時補寫當天報告與權益紀錄（今天有跑過分析、且還沒寫過收盤報告時）。

        收盤前停止：寫的是「停止當下」的報告，之後重新啟動並跑到收盤，13:35 會再覆寫成收盤版本。
        """
        try:
            now = now_tpe()
            today = now.date().isoformat()
            st = self.store.state()
            if st.get("last_report_day") == today or not self.store.log_entries(day=today, mode="live"):
                return
            path = await self.write_daily_report(today)
            closed = (now.hour, now.minute) >= REPORT_AFTER
            extra = {"last_report_day": today} if closed else {}
            self.store.update_state(last_report=str(path), **extra)
            logger.info("停止前已補寫 %s 報告：%s", today, path)
        except Exception as exc:                      # 補寫失敗不影響停止
            logger.warning("停止前補寫報告失敗：%s", exc)

    async def run_replay(self, days: int, max_cost: float) -> None:
        """回放：每輪是一個交易日（收盤時點），跑完產生該日報告後推進一天。"""
        self._heartbeat(enabled=True, pid=os.getpid(), mode="replay", status="回放執行中",
                        started_at=now_tpe().isoformat(timespec="seconds"))
        start = get_ledger().total_cost()
        self._looping = True
        try:
            for i in range(days):
                if not self.store.state().get("enabled"):
                    break
                day = self.replay.current_date().isoformat()
                self._heartbeat(status=f"回放 {day}（{i + 1}/{days}）")
                res = await self.run_round(max_cost=max_cost, cost_start=start)
                await self.write_daily_report(day)
                self._heartbeat(last_round_at=res.time, last_summary=res.summary_md())
                if res.skipped and ("花費上限" in res.skipped or "預算" in res.skipped):
                    break
                if self.replay.status()["days_remaining"] == 0:
                    break
                self.replay.advance(1)
        finally:
            self.store.update_state(enabled=False, pid=None, status="已停止")


# ---------------------------------------------------------------------------
# 從介面啟動（獨立子行程，關掉瀏覽器也不會停）
# ---------------------------------------------------------------------------

def start_background(args: list[str], mode: str, store: AutopilotStore | None = None) -> int:
    import subprocess

    from config import BASE_DIR

    store = store or AutopilotStore.default()
    if store.is_running():
        raise RuntimeError("自動模式已在執行中")
    store.root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MODE": mode, "PYTHONIOENCODING": "utf-8"}
    flags = 0
    if sys.platform == "win32":
        # 獨立於啟動它的程式：DETACHED（不綁主控台）＋ BREAKAWAY_FROM_JOB（不隨上層 Job 一起被結束）
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    # 先標記為啟動中，避免連按兩次啟動兩個程式；子行程結束時會自己改回已停止
    store.update_state(enabled=True, pid=None, mode=mode, status="啟動中",
                       heartbeat=now_tpe().isoformat(timespec="seconds"))
    cmd = [sys.executable, "-m", "agents.autopilot", *args]
    with store.process_log_path.open("a", encoding="utf-8") as log:
        kw = dict(cwd=str(BASE_DIR), env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
        try:
            proc = subprocess.Popen(cmd, creationflags=flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0), **kw)
        except OSError:
            # 上層 Job 不允許脫離時，退回一般背景啟動（此時關閉上層程式可能連帶結束自動模式）
            proc = subprocess.Popen(cmd, creationflags=flags, **kw)
    store.update_state(pid=proc.pid)
    return proc.pid


# ---------------------------------------------------------------------------
# 命令列
# ---------------------------------------------------------------------------

async def _main(args) -> int:
    import config

    store = AutopilotStore.default()
    if args.cmd == "prefs":
        if args.text:
            store.set_preferences(" ".join(args.text))
        print(store.preferences() or "（尚未設定投資偏好）")
        return 0
    if args.cmd == "status":
        print(json.dumps(store.state(), ensure_ascii=False, indent=1))
        print("執行中" if store.is_running() else "未執行")
        return 0
    if args.cmd == "stop":
        store.request_stop()
        print("已送出停止指令（最多約 30 秒內停止）")
        return 0

    if args.cmd == "replay" or getattr(args, "replay", False):
        config.set_mode("replay")
    pilot = Autopilot.default()
    if args.cmd == "report":
        print(await pilot.write_daily_report(args.day))
        return 0
    if args.cmd == "summary":
        path = await pilot.write_summary()
        print(path.read_text(encoding="utf-8"))
        return 0
    if args.cmd == "once":
        res = await pilot.run_round()
        print(res.summary_md())
        return 0
    if args.cmd == "run":
        if pilot.mode != "live":
            print("目前 MODE=replay；即時自動模式請設定 MODE=live，回放請用 replay 指令")
            return 1
        await pilot.run_live()
        return 0
    if args.cmd == "replay":
        await pilot.run_replay(args.days, args.max_cost)
        print(f"回放結束，報告在 {store.reports_dir('replay')}")
        return 0
    return 1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="自動模式（模擬交易）")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="即時模式：盤中定時自動選股與分析")
    sub.add_parser("once", help="只跑一輪")
    rp = sub.add_parser("replay", help="回放模式：每輪推進一個交易日")
    rp.add_argument("--days", type=int, default=20)
    rp.add_argument("--max-cost", type=float, default=5.0, help="這次回放的花費上限（美元）")
    pp = sub.add_parser("prefs", help="查看或設定投資偏好")
    pp.add_argument("text", nargs="*")
    sub.add_parser("status")
    sub.add_parser("stop")
    rr = sub.add_parser("report", help="產生每日報告")
    rr.add_argument("day", nargs="?")
    sm = sub.add_parser("summary", help="試跑成績摘要（報酬率、0050 對照、最大回撤、勝率）")
    sm.add_argument("--replay", action="store_true", help="看回放帳戶的成績")
    sys.exit(asyncio.run(_main(parser.parse_args())))


if __name__ == "__main__":
    main()
