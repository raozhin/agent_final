"""即時報價：mis.twse.com.tw（非正式 API）。

遵守 CLAUDE.md 的規定：
- 每 5 秒最多 1 次請求（RateLimiter，全域共用）
- 同一檔股票結果快取 5 秒（TTLCache）
- 逐筆交易下可能沒有當盤成交價 → 改用最佳買賣價推估
- 失敗時丟出 QuoteError，由 server 轉成錯誤訊息並建議切換 replay 模式

為了節省請求次數，多檔股票合併在同一次請求，且同時查上市（tse）與上櫃（otc），
mis 只會回傳實際存在的那一個。
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import time as _time
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable, Protocol

from .market_hours import TPE

logger = logging.getLogger(__name__)

MIS_URL = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp"
MIN_REQUEST_INTERVAL = 5.0   # 秒：兩次請求的最小間隔
QUOTE_CACHE_TTL = 5.0        # 秒：同一檔股票的快取時間
MAX_SYMBOLS_PER_REQUEST = 20
# 兩個 MCP Server 共用的限速狀態檔
SHARED_LIMITER_PATH = Path(__file__).resolve().parents[2] / "data" / ".mis_rate_limit"

_SYMBOL_RE = re.compile(r"^[0-9]{4,6}[A-Z]?$")


class QuoteError(Exception):
    """即時報價取得失敗。"""


def normalize_symbol(symbol: str) -> str:
    """把 '2330.TW'、' 2330 '、'00631l' 等寫法統一成 '2330'、'00631L'。"""
    s = str(symbol).strip().upper()
    for suffix in (".TWO", ".TW"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    if not _SYMBOL_RE.match(s):
        raise ValueError(f"股票代號格式錯誤：{symbol!r}（應為 4–6 位數字，例如 2330）")
    return s


# ---------------------------------------------------------------------------
# 限速與快取
# ---------------------------------------------------------------------------

class RateLimiter:
    """確保兩次請求至少間隔 min_interval 秒；不足時等待（不是拒絕）。"""

    def __init__(
        self,
        min_interval: float = MIN_REQUEST_INTERVAL,
        clock: Callable[[], float] = _time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None
        self._lock = asyncio.Lock()

    async def acquire(self) -> float:
        """取得發送請求的許可，回傳實際等待的秒數。"""
        async with self._lock:
            waited = 0.0
            if self._last is not None:
                wait = self._last + self.min_interval - self._clock()
                if wait > 0:
                    await self._sleep(wait)
                    waited = wait
            self._last = self._clock()
            return waited


class SharedRateLimiter:
    """跨 process 共用的限速器。

    台股資料 Server 與模擬帳戶 Server 是兩個不同的 process，都會向 mis.twse 請求，
    若各自限速，合計可能超過「每 5 秒 1 次」。這裡用一個狀態檔記錄
    「下一個可用的請求時間點」，以作業系統檔案鎖確保同時只有一個 process 讀寫：

    1. 鎖住檔案 → 讀出 next_slot
    2. 我的時段 = max(現在, next_slot)；寫回 next_slot = 我的時段 + min_interval
    3. 解鎖 → 睡到我的時段再發請求
    睡眠期間不持有鎖，其他 process 可以繼續排隊預約下一個時段。
    """

    def __init__(
        self,
        state_path: str | Path,
        min_interval: float = MIN_REQUEST_INTERVAL,
        clock: Callable[[], float] = _time.time,   # 跨 process 必須用牆上時間
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.state_path = Path(state_path)
        self.min_interval = min_interval
        self._clock = clock
        self._sleep = sleep

    async def acquire(self) -> float:
        slot = await asyncio.to_thread(self._reserve_slot)
        wait = slot - self._clock()
        if wait > 0:
            await self._sleep(wait)
            return wait
        return 0.0

    def _reserve_slot(self) -> float:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_path, "a+b") as f:
            _lock_file(f)
            try:
                f.seek(0)
                raw = f.read().decode("ascii", errors="ignore").strip()
                try:
                    next_slot = float(raw) if raw else 0.0
                except ValueError:
                    next_slot = 0.0
                now = self._clock()
                # 防呆：狀態檔時間異常地遠在未來（例如時鐘被調過），就重新開始
                if next_slot > now + 60:
                    next_slot = 0.0
                slot = max(now, next_slot)
                f.seek(0)
                f.truncate()
                f.write(f"{slot + self.min_interval:.3f}".encode("ascii"))
                f.flush()
                return slot
            finally:
                _unlock_file(f)


def _lock_file(f) -> None:
    """取得檔案的獨佔鎖（會等待其他 process 釋放）。"""
    if sys.platform == "win32":
        import msvcrt

        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError:  # LK_LOCK 約 10 秒後仍拿不到會丟例外，繼續等
                continue
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX)


def _unlock_file(f) -> None:
    if sys.platform == "win32":
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class TTLCache:
    """簡單的過期快取：每筆資料在 ttl 秒後失效。"""

    def __init__(self, ttl: float, clock: Callable[[], float] = _time.monotonic):
        self.ttl = ttl
        self._clock = clock
        self._data: dict[str, tuple[float, object]] = {}

    def get(self, key: str):
        item = self._data.get(key)
        if item is None:
            return None
        expires_at, value = item
        if self._clock() >= expires_at:
            del self._data[key]
            return None
        return value

    def set(self, key: str, value) -> None:
        self._data[key] = (self._clock() + self.ttl, value)


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------

def _to_price(value) -> float | None:
    """把 mis 的價格字串轉成 float；'-'、空字串、0 都視為沒有價格。"""
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if price > 0 else None


def _first_level(value) -> float | None:
    """取五檔報價字串（'2015.0000_2020.0000_..._'）的第一檔。"""
    if not value or value == "-":
        return None
    return _to_price(str(value).split("_")[0])


def parse_quote(item: dict) -> dict:
    """把 mis 回傳的單檔資料轉成乾淨的報價 dict。

    price 的來源優先順序（price_source）：
    1. last_trade：當盤成交價 z
    2. mid_quote：最佳買價與最佳賣價的中間價
    3. best_bid / best_ask：只有單邊報價時（例如漲停或跌停鎖死）
    4. prev_close：都沒有時退回昨收價
    """
    last_trade = _to_price(item.get("z"))
    best_bid = _first_level(item.get("b"))
    best_ask = _first_level(item.get("a"))
    prev_close = _to_price(item.get("y"))

    if last_trade is not None:
        price, source = last_trade, "last_trade"
    elif best_bid is not None and best_ask is not None:
        price, source = round((best_bid + best_ask) / 2, 4), "mid_quote"
    elif best_bid is not None:
        price, source = best_bid, "best_bid"
    elif best_ask is not None:
        price, source = best_ask, "best_ask"
    else:
        price, source = prev_close, "prev_close"

    change = change_pct = None
    if price is not None and prev_close:
        change = round(price - prev_close, 4)
        change_pct = round(change / prev_close * 100, 2)

    quote_time = None
    if item.get("tlong"):
        try:
            quote_time = datetime.fromtimestamp(int(item["tlong"]) / 1000, TPE).strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            quote_time = None

    try:
        volume_lots = int(item.get("v"))
    except (TypeError, ValueError):
        volume_lots = None

    return {
        "symbol": item.get("c"),
        "name": item.get("n"),
        "market": item.get("ex"),          # tse：上市；otc：上櫃
        "price": price,
        "price_source": source,
        "last_trade": last_trade,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "open": _to_price(item.get("o")),
        "high": _to_price(item.get("h")),
        "low": _to_price(item.get("l")),
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "volume_lots": volume_lots,        # 累計成交量（張）
        "limit_up": _to_price(item.get("u")),
        "limit_down": _to_price(item.get("w")),
        "quote_time": quote_time,
    }


# ---------------------------------------------------------------------------
# 用戶端
# ---------------------------------------------------------------------------

class Limiter(Protocol):
    """RateLimiter 與 SharedRateLimiter 共同的介面。"""

    async def acquire(self) -> float: ...


class RealtimeQuoteClient:
    """即時報價用戶端：先查快取，沒有的才合併成一次請求並經過限速。"""

    def __init__(
        self,
        fetch_json: Callable[..., Awaitable[object]],
        limiter: "Limiter | None" = None,
        cache: TTLCache | None = None,
    ):
        self._fetch_json = fetch_json
        self.limiter = limiter or RateLimiter()
        self.cache = cache or TTLCache(QUOTE_CACHE_TTL)
        self._fetch_lock = asyncio.Lock()

    async def get_quotes(self, symbols: list[str]) -> dict[str, dict]:
        """取得多檔報價，回傳 {代號: 報價}；查無此股的代號不會出現在結果中。

        網路或格式錯誤會丟出 QuoteError。
        """
        codes = list(dict.fromkeys(normalize_symbol(s) for s in symbols))
        if len(codes) > MAX_SYMBOLS_PER_REQUEST:
            raise ValueError(f"一次最多查詢 {MAX_SYMBOLS_PER_REQUEST} 檔")

        # 同時間只允許一個請求在跑，避免兩個呼叫同時錯過快取而重複請求
        async with self._fetch_lock:
            result = {c: q for c in codes if (q := self.cache.get(c)) is not None}
            missing = [c for c in codes if c not in result]
            if missing:
                fetched = await self._fetch(missing)
                for code, quote in fetched.items():
                    self.cache.set(code, quote)
                result.update(fetched)
        return {c: result[c] for c in codes if c in result}

    async def _fetch(self, codes: list[str]) -> dict[str, dict]:
        ex_ch = "|".join(f"{m}_{c}.tw" for c in codes for m in ("tse", "otc"))
        await self.limiter.acquire()
        try:
            data = await self._fetch_json(MIS_URL, params={"ex_ch": ex_ch, "json": "1", "delay": "0"})
        except Exception as exc:
            raise QuoteError(f"連線 mis.twse.com.tw 失敗：{type(exc).__name__}: {exc}") from exc

        if not isinstance(data, dict) or data.get("rtcode") != "0000":
            msg = data.get("rtmessage") if isinstance(data, dict) else "回傳格式錯誤"
            raise QuoteError(f"mis.twse.com.tw 回應異常：{msg}")

        quotes: dict[str, dict] = {}
        for item in data.get("msgArray", []):
            code = item.get("c")
            if code:  # 不存在的市場別會回傳 c="" 的空資料，略過
                quotes[code] = parse_quote(item)
        return quotes
