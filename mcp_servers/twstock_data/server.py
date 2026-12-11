"""台股資料 MCP Server（FastMCP，stdio）。

啟動方式（在專案根目錄）：
    python -m mcp_servers.twstock_data.server
或直接：
    python mcp_servers/twstock_data/server.py

提供的工具：
- market_status：是否為交易時段
- get_quote / get_quotes：即時報價（mis.twse，限速 + 快取）
- get_kline：最近 N 根日 K（yfinance）
- get_indicators：技術指標快照（由 tools/indicators.py 計算）
- get_daily_summary：證交所盤後資料（OpenAPI）

所有工具都回傳 dict：成功時 ok=True，失敗時 ok=False 並附 error 與 suggestion，
不會丟例外讓 Agent 或程式崩潰。
注意：stdio 模式下 stdout 是 MCP 通訊管道，程式不可 print，記錄一律寫到 stderr。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# 以腳本方式執行時，把專案根目錄加入 sys.path，才能 import tools 與 mcp_servers
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastmcp import FastMCP  # noqa: E402

from mcp_servers.twstock_data.history import (  # noqa: E402
    HistoryClient,
    HistoryError,
    TwseDailyClient,
    bars_to_records,
)
from mcp_servers.twstock_data.http_utils import fetch_json  # noqa: E402
from mcp_servers.twstock_data.market_hours import HolidayCalendar, market_status  # noqa: E402
from mcp_servers.twstock_data.realtime import (  # noqa: E402
    SHARED_LIMITER_PATH,
    QuoteError,
    RealtimeQuoteClient,
    SharedRateLimiter,
    normalize_symbol,
)
from tools.indicators import indicator_snapshot  # noqa: E402

logger = logging.getLogger("twstock_data")

REPLAY_SUGGESTION = "即時資料暫時無法取得，建議切換 replay（歷史回放）模式。"


def _error(exc: Exception) -> dict:
    """把例外轉成給 Agent 看的錯誤 dict。"""
    if isinstance(exc, ValueError):
        return {"ok": False, "error": str(exc), "suggestion": "請確認股票代號或參數是否正確。"}
    if isinstance(exc, (QuoteError, HistoryError)):
        return {"ok": False, "error": str(exc), "suggestion": REPLAY_SUGGESTION}
    logger.exception("未預期的錯誤")
    return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "suggestion": REPLAY_SUGGESTION}


from config import settings  # noqa: E402
from mcp_servers.twstock_data.replay import (  # noqa: E402
    ReplayDailyClient,
    ReplayHistoryClient,
    ReplayQuoteClient,
    replay_market_status,
)
from mcp_servers.twstock_data.replay import default_data as default_replay_data  # noqa: E402


class TwStockService:
    """實際的業務邏輯；MCP 工具只是薄薄一層包裝，方便單元測試直接替換用戶端。"""

    def __init__(
        self,
        quotes: RealtimeQuoteClient,
        history: HistoryClient,
        daily: TwseDailyClient,
        calendar: HolidayCalendar | None,
        replay=None,
    ):
        self.quotes = quotes
        self.history = history
        self.daily = daily
        self.calendar = calendar
        self.replay = replay   # 回放模式時為 ReplayData，市場狀態改用回放日

    @classmethod
    def default(cls) -> "TwStockService":
        if settings.mode == "replay":
            return cls.replay_mode(default_replay_data())
        return cls(
            # 與模擬帳戶 Server 共用限速，確保合計每 5 秒最多 1 次請求
            quotes=RealtimeQuoteClient(fetch_json, limiter=SharedRateLimiter(SHARED_LIMITER_PATH)),
            history=HistoryClient(),
            daily=TwseDailyClient(fetch_json),
            calendar=HolidayCalendar(fetch_json),
        )

    @classmethod
    def replay_mode(cls, data) -> "TwStockService":
        """歷史回放：報價、日 K、盤後資料都從回放資料讀取，不連網路。"""
        return cls(quotes=ReplayQuoteClient(data), history=ReplayHistoryClient(data),
                   daily=ReplayDailyClient(data), calendar=None, replay=data)

    async def market_status(self) -> dict:
        if self.replay is not None:
            return replay_market_status(self.replay)
        holidays = await self.calendar.get()
        status = market_status(holidays=holidays)
        if self.calendar.last_error:
            status["warning"] = self.calendar.last_error
        return {"ok": True, **status}

    async def get_quotes(self, symbols: list[str]) -> dict:
        try:
            quotes = await self.quotes.get_quotes(symbols)
            status = await self.market_status()
            not_found = [s for s in symbols if _safe_code(s) not in quotes]
            return {
                "ok": True,
                "market_open": status["is_open"],
                "market_message": status["message"],
                "quotes": list(quotes.values()),
                "not_found": not_found,
            }
        except Exception as exc:
            return _error(exc)

    async def get_quote(self, symbol: str) -> dict:
        result = await self.get_quotes([symbol])
        if not result["ok"]:
            return result
        if not result["quotes"]:
            return {"ok": False, "error": f"查無股票代號 {symbol}", "suggestion": "請確認股票代號是否正確。"}
        return {
            "ok": True,
            "market_open": result["market_open"],
            "market_message": result["market_message"],
            "quote": result["quotes"][0],
        }

    async def get_kline(self, symbol: str, days: int = 60) -> dict:
        try:
            if not 1 <= days <= 250:
                raise ValueError("days 必須介於 1 到 250")
            df, info = await self.history.get_daily(symbol, period="1y")
            return {"ok": True, **info, "bars": bars_to_records(df, days)}
        except Exception as exc:
            return _error(exc)

    async def get_indicators(self, symbol: str) -> dict:
        try:
            df, info = await self.history.get_daily(symbol, period="1y")
            snapshot = indicator_snapshot(df)
            note = "指標以已收盤的日 K 計算。"
            if info["excluded_partial_today"]:
                note += "今天的 K 線尚未收盤，已排除；盤中價格請另查即時報價。"
            if info.get("replay_date"):
                note = f"回放模式：指標只用到回放日 {info['replay_date']} 收盤為止的日 K。"
            return {"ok": True, **info, "note": note, "indicators": snapshot}
        except Exception as exc:
            return _error(exc)

    async def get_daily_summary(self, symbol: str) -> dict:
        try:
            row = await self.daily.get(symbol)
            if row is None:
                return {
                    "ok": False,
                    "error": f"證交所盤後資料查無 {symbol}",
                    "suggestion": "此資料只含上市股票；上櫃股票請改用 get_kline。",
                }
            return {"ok": True, "summary": row}
        except Exception as exc:
            return _error(exc)


def _safe_code(symbol: str) -> str | None:
    try:
        return normalize_symbol(symbol)
    except ValueError:
        return None


def create_server(service: TwStockService | None = None) -> FastMCP:
    """建立 MCP Server 並註冊工具。測試時可傳入使用假用戶端的 service。"""
    svc = service or TwStockService.default()
    # include_fastmcp_meta=False：fastmcp 2.x 預設會加 "_fastmcp" metadata，MAF 1.19 不接受此欄位名稱
    mcp = FastMCP(
        include_fastmcp_meta=False,
        name="twstock_data",
        instructions="台股資料服務：即時報價、日 K、技術指標、交易時段、證交所盤後資料。所有數字皆由程式計算。",
    )

    @mcp.tool
    async def market_status() -> dict:
        """查詢台股目前是否為交易時段（台北時間平日 09:00–13:30，排除休市日）。"""
        return await svc.market_status()

    @mcp.tool
    async def get_quote(symbol: str) -> dict:
        """查詢單一股票即時報價。symbol 為台股代號，例如 "2330"。
        price_source 說明價格來源：last_trade 成交價、mid_quote 買賣中間價、best_bid/best_ask 單邊報價、prev_close 昨收、replay_close 回放日收盤價（實際成交價）。"""
        return await svc.get_quote(symbol)

    @mcp.tool
    async def get_quotes(symbols: list[str]) -> dict:
        """一次查詢多檔股票即時報價（最多 20 檔），例如 ["2330", "2317"]。"""
        return await svc.get_quotes(symbols)

    @mcp.tool
    async def get_kline(symbol: str, days: int = 60) -> dict:
        """取得最近 days 根日 K 線（開高低收量），days 介於 1–250。盤中未收盤的今日 K 線會被排除。"""
        return await svc.get_kline(symbol, days)

    @mcp.tool
    async def get_indicators(symbol: str) -> dict:
        """取得技術指標快照：MA5/20/60、RSI14、KD(9)、MACD(12,26,9)、布林通道(20,2)與交叉/超買超賣訊號。
        所有數值由程式計算，請直接引用，不要自行重算。"""
        return await svc.get_indicators(symbol)

    @mcp.tool
    async def get_daily_summary(symbol: str) -> dict:
        """查詢證交所官方盤後資料（最近一個交易日的開高低收、成交量、成交金額），僅限上市股票。"""
        return await svc.get_daily_summary(symbol)

    return mcp


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    create_server().run(show_banner=False)


if __name__ == "__main__":
    main()
