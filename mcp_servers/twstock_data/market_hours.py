"""台股交易時段判斷。

- 交易時段：台北時間週一到週五 09:00–13:30
- 休市日：證交所 OpenAPI「有價證券集中交易市場開（休）市日期」
  注意清單中也包含「開始交易日」「最後交易日」這類「照常開市」的日子，要排除
- 取得休市日失敗時，只用週末與時間判斷（優雅降級，不讓程式崩潰）
"""

from __future__ import annotations

import logging
import time as _time
from datetime import date, datetime, time, timedelta, timezone
from typing import Awaitable, Callable

logger = logging.getLogger(__name__)

# 台灣沒有日光節約時間，固定 UTC+8 即可（不需額外安裝 tzdata）
TPE = timezone(timedelta(hours=8))
MARKET_OPEN = time(9, 0)
MARKET_CLOSE = time(13, 30)

HOLIDAY_URL = "https://openapi.twse.com.tw/v1/holidaySchedule/holidaySchedule"
# 名稱含這些字的項目是「照常交易」的日子，不算休市
_TRADING_DAY_KEYWORDS = ("開始交易", "最後交易")


def now_tpe() -> datetime:
    """目前的台北時間。"""
    return datetime.now(TPE)


def roc_to_date(roc: str) -> date:
    """民國年日期字串轉 date，例如 '1160101' → 2027-01-01。"""
    roc = roc.strip()
    if len(roc) != 7 or not roc.isdigit():
        raise ValueError(f"民國日期格式錯誤：{roc!r}")
    return date(int(roc[:3]) + 1911, int(roc[3:5]), int(roc[5:7]))


def parse_holidays(rows: list[dict]) -> dict[date, str]:
    """解析證交所休市日清單，回傳 {日期: 名稱}，排除照常交易的日子。"""
    holidays: dict[date, str] = {}
    for row in rows:
        name = str(row.get("Name", ""))
        if any(k in name for k in _TRADING_DAY_KEYWORDS):
            continue
        try:
            holidays[roc_to_date(str(row.get("Date", "")))] = name
        except ValueError:
            logger.warning("略過無法解析的休市日資料：%s", row)
    return holidays


def market_status(now: datetime | None = None, holidays: dict[date, str] | None = None) -> dict:
    """判斷目前是否為交易時段。

    回傳：
    - is_open：是否在交易時段內
    - reason：open / weekend / holiday / before_open / after_close
    - message：給使用者看的中文說明
    """
    now = (now or now_tpe()).astimezone(TPE)
    today = now.date()
    holidays = holidays or {}
    base = {"now": now.strftime("%Y-%m-%d %H:%M:%S"), "is_open": False}

    if today.weekday() >= 5:
        return {**base, "reason": "weekend", "message": "今天是週末，台股休市。即時模式只能看到最後收盤資料，建議切換 replay 模式。"}
    if today in holidays:
        return {**base, "reason": "holiday", "message": f"今天休市（{holidays[today]}）。建議切換 replay 模式。"}
    if now.time() < MARKET_OPEN:
        return {**base, "reason": "before_open", "message": "尚未開盤（09:00 開盤），目前報價為前一交易日資料。"}
    if now.time() > MARKET_CLOSE:
        return {**base, "reason": "after_close", "message": "已收盤（13:30 收盤），目前報價為今日收盤資料。如需模擬盤中決策，建議切換 replay 模式。"}
    return {**base, "is_open": True, "reason": "open", "message": "交易時段中。"}


class HolidayCalendar:
    """休市日快取：一天只向證交所查詢一次，失敗時回傳空集合並記錄錯誤。"""

    def __init__(
        self,
        fetch_json: Callable[[str], Awaitable[object]],
        ttl_seconds: float = 24 * 3600,
        clock: Callable[[], float] = _time.monotonic,
    ):
        self._fetch_json = fetch_json
        self._ttl = ttl_seconds
        self._clock = clock
        self._holidays: dict[date, str] = {}
        self._expires_at = float("-inf")
        self.last_error: str | None = None

    async def get(self) -> dict[date, str]:
        if self._clock() < self._expires_at:
            return self._holidays
        try:
            rows = await self._fetch_json(HOLIDAY_URL)
            if not isinstance(rows, list):
                raise ValueError("休市日資料格式不是陣列")
            self._holidays = parse_holidays(rows)
            self.last_error = None
            self._expires_at = self._clock() + self._ttl
        except Exception as exc:  # 取得失敗：只用週末與時間判斷，10 分鐘後再試
            logger.warning("取得休市日失敗：%s", exc)
            self.last_error = f"無法取得休市日清單（{exc}），僅以週末與時間判斷"
            self._expires_at = self._clock() + 600
        return self._holidays
