"""歷史回放模式（MODE=replay）。

設計（日 K 回放）：
- 回放資料：data/replay/{代號}.csv（日 K）＋ meta.json（名稱、yfinance 代號）
- 回放時鐘：data/replay/clock.json 記錄「回放日 D」；多個 process（介面、兩個 MCP Server）共用同一個檔案，
  介面按「下一個交易日」後，各 Server 下次查詢就會用新的日期
- 模擬「D 日收盤時」做決策：
  - 報價 = D 日收盤價（price_source="replay_close"）
  - 技術指標只用到 D 日為止的 K 線（不偷看未來）
  - 模擬下單以 D 日收盤價成交
- 回放不需要網路（除了事先下載資料），所以是開盤 Demo 時網路或報價出問題的備案

命令列（事先下載資料）：
    python -m mcp_servers.twstock_data.replay download 2330 2884 --start 2025-06-01
    python -m mcp_servers.twstock_data.replay status
    python -m mcp_servers.twstock_data.replay set-date 2026-11-20
    python -m mcp_servers.twstock_data.replay next
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.indicators import normalize_ohlcv  # noqa: E402

from .history import HistoryError  # noqa: E402
from .market_hours import TPE, now_tpe  # noqa: E402
from .realtime import QuoteError, normalize_symbol  # noqa: E402

WEEKDAYS = "一二三四五六日"
REPLAY_PRICE_SOURCE = "replay_close"
CLOSE_TIME = "13:30:00"
# 沒有設定回放日時，預設停在最後一個交易日往前這麼多天，保留可以往後推進的空間
DEFAULT_DAYS_BEFORE_END = 20


class ReplayDataError(Exception):
    """回放資料不存在或日期不正確。"""


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 資料與時鐘
# ---------------------------------------------------------------------------

class ReplayData:
    """回放資料夾：讀寫日 K、股票名稱與回放日期。"""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self._cache: dict[str, tuple[float, pd.DataFrame]] = {}

    # ---- 檔案位置 ----
    def csv_path(self, code: str) -> Path:
        return self.dir / f"{code}.csv"

    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    @property
    def clock_path(self) -> Path:
        return self.dir / "clock.json"

    # ---- 日 K ----
    def symbols(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.csv"))

    def save_bars(self, code: str, df: pd.DataFrame, name: str | None, ticker: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        df = normalize_ohlcv(df)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
        df.index = pd.to_datetime(df.index).date
        df.index.name = "date"
        df.to_csv(self.csv_path(code), float_format="%.4f")
        meta = self.meta()
        meta[code] = {"name": name, "ticker": ticker}
        _write_json_atomic(self.meta_path, meta)

    def bars(self, code: str) -> pd.DataFrame:
        """讀取全部日 K（依檔案修改時間快取）。"""
        path = self.csv_path(code)
        if not path.exists():
            raise ReplayDataError(
                f"回放資料沒有 {code}，請先執行：python -m mcp_servers.twstock_data.replay download {code}")
        mtime = path.stat().st_mtime
        cached = self._cache.get(code)
        if cached and cached[0] == mtime:
            return cached[1]
        df = pd.read_csv(path, index_col="date", parse_dates=["date"])
        self._cache[code] = (mtime, df)
        return df

    def meta(self) -> dict:
        if not self.meta_path.exists():
            return {}
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def name_of(self, code: str) -> str | None:
        return (self.meta().get(code) or {}).get("name")

    # ---- 交易日 ----
    def trading_days(self) -> list[date]:
        """所有回放資料中出現過的日期（交易日）。"""
        days: set[date] = set()
        for code in self.symbols():
            days.update(d.date() for d in self.bars(code).index)
        if not days:
            raise ReplayDataError("尚未下載任何回放資料，請先執行：python -m mcp_servers.twstock_data.replay download 2330")
        return sorted(days)

    # ---- 回放時鐘 ----
    def current_date(self) -> date:
        days = self.trading_days()
        if self.clock_path.exists():
            d = date.fromisoformat(json.loads(self.clock_path.read_text(encoding="utf-8"))["date"])
            if d in days:
                return d
            earlier = [x for x in days if x <= d]
            return earlier[-1] if earlier else days[0]
        return days[max(0, len(days) - 1 - DEFAULT_DAYS_BEFORE_END)]

    def set_date(self, d: date) -> date:
        """設定回放日；不是交易日時，改用之前最近的交易日。"""
        days = self.trading_days()
        earlier = [x for x in days if x <= d]
        if not earlier:
            raise ReplayDataError(f"{d} 早於回放資料的第一天 {days[0]}")
        chosen = earlier[-1]
        self.dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(self.clock_path, {"date": chosen.isoformat()})
        return chosen

    def advance(self, n: int = 1) -> date:
        """往後推進 n 個交易日（到最後一天就停住）。"""
        days = self.trading_days()
        i = days.index(self.current_date())
        return self.set_date(days[min(len(days) - 1, max(0, i + n))])

    def status(self) -> dict:
        days = self.trading_days()
        d = self.current_date()
        return {
            "replay_date": d.isoformat(),
            "weekday": WEEKDAYS[d.weekday()],
            "first_date": days[0].isoformat(),
            "last_date": days[-1].isoformat(),
            "days_remaining": len(days) - 1 - days.index(d),
            "symbols": self.symbols(),
        }

    def now(self, real_now: Callable[[], datetime] = now_tpe) -> datetime:
        """回放用的「現在時間」：日期是回放日、時間是真實時間（讓核准單號的有效時間照常運作）。"""
        real = real_now().astimezone(TPE)
        return datetime.combine(self.current_date(), real.time(), tzinfo=TPE)


# ---------------------------------------------------------------------------
# 給行情服務用的回放用戶端（介面與即時用戶端相同）
# ---------------------------------------------------------------------------

def _round(x) -> float | None:
    return None if x is None or pd.isna(x) else round(float(x), 2)


class ReplayQuoteClient:
    """回放報價：回放日的收盤價。回傳格式與 RealtimeQuoteClient.get_quotes 相同。"""

    def __init__(self, data: ReplayData):
        self.data = data

    def quote(self, code: str) -> dict:
        d = self.data.current_date()
        df = self.data.bars(code)
        upto = df[df.index.date <= d]
        if upto.empty or upto.index[-1].date() != d:
            raise ReplayDataError(f"{code} 在回放日 {d} 沒有交易資料（可能停牌或資料不完整）")
        bar = upto.iloc[-1]
        prev_close = _round(upto.iloc[-2]["close"]) if len(upto) >= 2 else None
        close = _round(bar["close"])
        change = round(close - prev_close, 2) if prev_close else None
        meta = self.data.meta().get(code) or {}
        return {
            "symbol": code,
            "name": meta.get("name"),
            "market": "otc" if str(meta.get("ticker", "")).endswith(".TWO") else "tse",
            "price": close,
            "price_source": REPLAY_PRICE_SOURCE,
            "last_trade": close,
            "best_bid": None,
            "best_ask": None,
            "open": _round(bar["open"]),
            "high": _round(bar["high"]),
            "low": _round(bar["low"]),
            "prev_close": prev_close,
            "change": change,
            "change_pct": round(change / prev_close * 100, 2) if change is not None else None,
            "volume_lots": int(bar["volume"] // 1000) if not pd.isna(bar["volume"]) else None,
            "limit_up": None,
            "limit_down": None,
            "quote_time": f"{d.isoformat()} {CLOSE_TIME}",
        }

    async def get_quotes(self, symbols: list[str]) -> dict[str, dict]:
        codes = [normalize_symbol(s) for s in symbols]
        result = {}
        for code in codes:
            try:
                result[code] = self.quote(code)
            except ReplayDataError as exc:
                if len(codes) == 1:
                    raise QuoteError(str(exc)) from exc
        return result


class ReplayHistoryClient:
    """回放日 K：只回傳回放日（含）以前的 K 線。介面與 HistoryClient.get_daily 相同。"""

    def __init__(self, data: ReplayData):
        self.data = data

    async def get_daily(self, symbol: str, period: str = "6mo") -> tuple[pd.DataFrame, dict]:
        code = normalize_symbol(symbol)
        try:
            df = self.data.bars(code)
        except ReplayDataError as exc:
            raise HistoryError(str(exc)) from exc
        d = self.data.current_date()
        df = df[df.index.date <= d]
        if df.empty:
            raise HistoryError(f"{code} 在回放日 {d} 之前沒有資料")
        ticker = (self.data.meta().get(code) or {}).get("ticker") or f"{code}.TW"
        return df, {"symbol": code, "ticker": ticker, "excluded_partial_today": False,
                    "replay_date": d.isoformat()}


class ReplayDailyClient:
    """回放日的「盤後資料」（介面與 TwseDailyClient.get 相同）。"""

    def __init__(self, data: ReplayData):
        self.data = data

    async def get(self, symbol: str) -> dict | None:
        try:
            q = ReplayQuoteClient(self.data).quote(normalize_symbol(symbol))
        except ReplayDataError:
            return None
        return {"code": q["symbol"], "name": q["name"], "date": q["quote_time"][:10],
                "open": q["open"], "high": q["high"], "low": q["low"], "close": q["price"],
                "change": q["change"], "volume_lots": q["volume_lots"]}


def replay_market_status(data: ReplayData) -> dict:
    """回放模式的市場狀態：一律視為「回放日收盤時點」，可模擬下單。"""
    try:
        st = data.status()
    except ReplayDataError as exc:
        return {"ok": False, "is_open": False, "reason": "replay_no_data", "message": str(exc)}
    return {
        "ok": True,
        "is_open": True,
        "reason": "replay",
        "replay_date": st["replay_date"],
        "message": f"回放模式：模擬 {st['replay_date']}（週{st['weekday']}）收盤時點，報價為當日收盤價。",
    }


# ---------------------------------------------------------------------------
# 下載
# ---------------------------------------------------------------------------

def _yf_download(ticker: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf

    # end 是「不包含」，所以加一天
    return yf.download(ticker, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                       interval="1d", progress=False, auto_adjust=False, threads=False)


def download(data: ReplayData, symbols: list[str], start: date, end: date,
             fetch: Callable[[str, date, date], pd.DataFrame] = _yf_download,
             names: dict[str, str] | None = None) -> dict[str, str]:
    """下載日 K 存成回放資料；回傳 {代號: 結果說明}。先試 .TW（上市），沒有再試 .TWO（上櫃）。"""
    import logging

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    results = {}
    for s in symbols:
        code = normalize_symbol(s)
        for ticker in (f"{code}.TW", f"{code}.TWO"):
            try:
                raw = fetch(ticker, start, end)
            except Exception as exc:  # 網路錯誤：試下一個市場，最後回報
                results[code] = f"失敗：{type(exc).__name__}: {exc}"
                continue
            if raw is not None and not raw.empty:
                data.save_bars(code, raw, (names or {}).get(code), ticker)
                results[code] = f"{ticker} {len(data.bars(code))} 根日 K"
                break
        else:
            results.setdefault(code, "失敗：查無資料")
    return results


def _lookup_names(codes: list[str]) -> dict[str, str]:
    """用即時報價查一次股票名稱（失敗就不填，不影響回放）。"""
    import asyncio

    from .http_utils import fetch_json
    from .realtime import RealtimeQuoteClient

    from .realtime import MAX_SYMBOLS_PER_REQUEST

    async def run() -> dict[str, str]:
        client, names = RealtimeQuoteClient(fetch_json), {}
        for i in range(0, len(codes), MAX_SYMBOLS_PER_REQUEST):
            if i:
                await asyncio.sleep(5.1)          # mis.twse：每 5 秒最多 1 次請求
            try:
                quotes = await client.get_quotes(codes[i:i + MAX_SYMBOLS_PER_REQUEST])
            except Exception:
                continue
            names.update({c: q.get("name") for c, q in quotes.items() if q.get("name")})
        return names

    try:
        return asyncio.run(run())
    except Exception:
        return {}


def default_download_symbols(settings) -> list[str]:
    """預設下載：REPLAY_SYMBOLS ＋ 自選清單 ＋ themes.json 的族群成員。"""
    from config import THEMES_PATH
    from tools.themes import all_members, load_themes

    out: list[str] = []
    for code in [*settings.replay_symbols, *settings.watchlist, *all_members(load_themes(THEMES_PATH))]:
        if code not in out:
            out.append(code)
    return out


def default_data() -> ReplayData:
    from config import REPLAY_DIR

    return ReplayData(REPLAY_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description="歷史回放資料管理")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_dl = sub.add_parser("download", help="下載日 K")
    p_dl.add_argument("symbols", nargs="*", help="股票代號；省略時用 REPLAY_SYMBOLS＋WATCHLIST＋themes.json 的族群成員")
    p_dl.add_argument("--start", help="開始日期（預設約 1.5 年前，指標需要足夠的歷史）")
    p_dl.add_argument("--end", help="結束日期（預設今天）")
    sub.add_parser("status", help="顯示回放資料與回放日")
    p_set = sub.add_parser("set-date", help="設定回放日")
    p_set.add_argument("date")
    p_next = sub.add_parser("next", help="推進到下一個交易日")
    p_next.add_argument("n", nargs="?", type=int, default=1)
    args = parser.parse_args()

    data = default_data()
    try:
        if args.cmd == "download":
            from config import settings

            symbols = args.symbols or default_download_symbols(settings)
            end = date.fromisoformat(args.end) if args.end else now_tpe().date()
            start = date.fromisoformat(args.start) if args.start else end - timedelta(days=550)
            codes = [normalize_symbol(s) for s in symbols]
            names = _lookup_names(codes)
            for code, msg in download(data, codes, start, end, names=names).items():
                print(f"{code} {names.get(code) or ''}：{msg}")
        elif args.cmd == "set-date":
            print("回放日：", data.set_date(date.fromisoformat(args.date)))
        elif args.cmd == "next":
            print("回放日：", data.advance(args.n))
        print(json.dumps(data.status(), ensure_ascii=False, indent=2))
    except ReplayDataError as exc:
        print(f"錯誤：{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
