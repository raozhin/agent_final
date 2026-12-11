"""歷史日 K 線（yfinance）與證交所盤後資料（OpenAPI）。

- yfinance 代號：上市加 .TW，上櫃加 .TWO；先試 .TW，查無資料再試 .TWO
- 日 K 快取 10 分鐘，避免重複下載
- 盤中「今天」那根 K 線還沒收完，會被排除，指標只用完整的日 K 計算
  （即時價格請另外查即時報價）
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, time
from typing import Awaitable, Callable

import pandas as pd

from tools.indicators import normalize_ohlcv

from .market_hours import TPE, now_tpe, roc_to_date
from .realtime import TTLCache, normalize_symbol

logger = logging.getLogger(__name__)
# 先試 .TW、查無再試 .TWO 是預期行為；關掉 yfinance 對「查無資料」的錯誤訊息，避免誤導
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

HISTORY_CACHE_TTL = 600           # 秒
DAILY_ALL_CACHE_TTL = 1800        # 秒
# 這個時間之前，當天的日 K 視為未完成（13:30 收盤，yfinance 更新有延遲）
DAILY_BAR_FINAL_AFTER = time(14, 0)
TWSE_DAILY_ALL_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"


class HistoryError(Exception):
    """歷史資料取得失敗。"""


def _default_download(ticker: str, period: str) -> pd.DataFrame:
    """以 yfinance 下載日 K（同步函數，會放到執行緒中執行）。"""
    import yfinance as yf

    return yf.download(
        ticker, period=period, interval="1d", progress=False, auto_adjust=False, threads=False
    )


def drop_partial_today(df: pd.DataFrame, now: datetime) -> tuple[pd.DataFrame, bool]:
    """若最後一根是今天且尚未收盤定案，將它移除。回傳 (資料, 是否有移除)。"""
    if df.empty:
        return df, False
    last = pd.Timestamp(df.index[-1])
    last_date = (last.tz_convert(TPE) if last.tzinfo else last).date()
    now = now.astimezone(TPE)
    if last_date == now.date() and now.time() < DAILY_BAR_FINAL_AFTER:
        return df.iloc[:-1], True
    return df, False


class HistoryClient:
    """日 K 線用戶端（含快取）。download 可替換成假函數以便測試。"""

    def __init__(
        self,
        download: Callable[[str, str], pd.DataFrame] = _default_download,
        cache: TTLCache | None = None,
        now: Callable[[], datetime] = now_tpe,
    ):
        self._download = download
        self.cache = cache or TTLCache(HISTORY_CACHE_TTL)
        self._now = now

    async def get_daily(self, symbol: str, period: str = "6mo") -> tuple[pd.DataFrame, dict]:
        """取得日 K，回傳 (標準化後的 DataFrame, 資訊 dict)。"""
        code = normalize_symbol(symbol)
        key = f"{code}:{period}"
        cached = self.cache.get(key)
        if cached is None:
            cached = await self._download_any_market(code, period)
            self.cache.set(key, cached)
        df, ticker = cached

        df, dropped = drop_partial_today(df, self._now())
        info = {"symbol": code, "ticker": ticker, "excluded_partial_today": dropped}
        return df, info

    async def _download_any_market(self, code: str, period: str) -> tuple[pd.DataFrame, str]:
        errors = []
        for ticker in (f"{code}.TW", f"{code}.TWO"):
            try:
                raw = await asyncio.to_thread(self._download, ticker, period)
                if raw is not None and not raw.empty:
                    return normalize_ohlcv(raw), ticker
                errors.append(f"{ticker} 無資料")
            except Exception as exc:
                errors.append(f"{ticker} {type(exc).__name__}: {exc}")
        raise HistoryError(f"找不到 {code} 的歷史 K 線（{'; '.join(errors)}）")


def bars_to_records(df: pd.DataFrame, limit: int) -> list[dict]:
    """把最後 limit 根 K 線轉成 JSON 友善的 list。"""
    rows = []
    for idx, r in df.tail(limit).iterrows():
        rows.append(
            {
                "date": str(idx)[:10],
                "open": round(float(r["open"]), 2),
                "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2),
                "close": round(float(r["close"]), 2),
                "volume": int(r["volume"]),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 證交所盤後資料
# ---------------------------------------------------------------------------

def _num(value) -> float | None:
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def parse_daily_all_row(row: dict) -> dict:
    """解析 STOCK_DAY_ALL 的單筆資料（日期為民國年，成交量單位為股）。"""
    try:
        trade_date = roc_to_date(str(row.get("Date", ""))).isoformat()
    except ValueError:
        trade_date = None
    volume = _num(row.get("TradeVolume"))
    return {
        "date": trade_date,
        "symbol": row.get("Code"),
        "name": row.get("Name"),
        "open": _num(row.get("OpeningPrice")),
        "high": _num(row.get("HighestPrice")),
        "low": _num(row.get("LowestPrice")),
        "close": _num(row.get("ClosingPrice")),
        "change": _num(row.get("Change")),
        "volume_shares": int(volume) if volume is not None else None,
        "trade_value": _num(row.get("TradeValue")),
        "transactions": _num(row.get("Transaction")),
    }


class TwseDailyClient:
    """證交所盤後全部上市股票日成交資訊（一次下載全部，快取 30 分鐘）。"""

    def __init__(self, fetch_json: Callable[..., Awaitable[object]], cache: TTLCache | None = None):
        self._fetch_json = fetch_json
        self.cache = cache or TTLCache(DAILY_ALL_CACHE_TTL)

    async def all_rows(self) -> list[dict]:
        """全部上市股票的盤後資料（自動模式選股用）。"""
        await self.get("2330")          # 確保已下載並快取
        return [parse_daily_all_row(r) for r in (self.cache.get("all") or {}).values()]

    async def get(self, symbol: str) -> dict | None:
        code = normalize_symbol(symbol)
        table = self.cache.get("all")
        if table is None:
            try:
                rows = await self._fetch_json(TWSE_DAILY_ALL_URL, timeout=30.0)
            except Exception as exc:
                raise HistoryError(f"連線證交所 OpenAPI 失敗：{type(exc).__name__}: {exc}") from exc
            if not isinstance(rows, list):
                raise HistoryError("證交所 OpenAPI 回傳格式錯誤")
            table = {str(r.get("Code")): r for r in rows}
            self.cache.set("all", table)
        row = table.get(code)
        return parse_daily_all_row(row) if row else None
