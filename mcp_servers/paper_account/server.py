"""模擬帳戶 MCP Server（FastMCP，stdio）——只做模擬交易，絕不連接真實券商。

啟動方式（在專案根目錄）：
    python -m mcp_servers.paper_account.server
重設帳戶（會先備份舊檔，不開放給 Agent）：
    python -m mcp_servers.paper_account.server --reset

提供的工具：
- get_account：現金、持股、市值、未實現／已實現損益、報酬率
- place_order：模擬下單（成交價由程式查即時報價，不由 LLM 提供）
- get_order_history：委託紀錄（含每筆的技術面／新聞面／風控理由）

注意：stdio 模式下 stdout 是 MCP 通訊管道，不可 print，記錄一律寫到 stderr。
"""

from __future__ import annotations

import argparse
import asyncio
import copy
from dataclasses import replace
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastmcp import FastMCP  # noqa: E402

from config import ACCOUNT_PATH, settings  # noqa: E402
from mcp_servers.paper_account.account import (  # noqa: E402
    AccountRules,
    OrderRejected,
    OrderRequest,
    Quote,
    account_summary,
    execute_order,
    record_order,
    validate_request,
)
from mcp_servers.paper_account.store import AccountStore, AccountStoreError  # noqa: E402
from mcp_servers.twstock_data.http_utils import fetch_json  # noqa: E402
from mcp_servers.twstock_data.market_hours import HolidayCalendar, market_status, now_tpe  # noqa: E402
from mcp_servers.twstock_data.realtime import (  # noqa: E402
    SHARED_LIMITER_PATH,
    QuoteError,
    RealtimeQuoteClient,
    SharedRateLimiter,
    normalize_symbol,
)

logger = logging.getLogger("paper_account")

REPLAY_SUGGESTION = "即時報價暫時無法取得，建議切換 replay（歷史回放）模式。"


# ---------------------------------------------------------------------------
# 報價來源
# ---------------------------------------------------------------------------

class PriceProvider(Protocol):
    """成交價來源的介面；步驟 10 的回放模式會提供另一個實作。"""

    async def get_quotes(self, codes: list[str]) -> dict[str, Quote]: ...

    async def can_trade(self) -> tuple[bool, str]: ...

    mode: str  # 記錄在每筆委託上，標示成交價來自 live 或 replay


class LivePriceProvider:
    """即時模式：用 mis.twse 即時報價成交，並檢查是否在交易時段。"""

    mode = "live"

    def __init__(self, client: RealtimeQuoteClient, calendar: HolidayCalendar, allow_after_hours: bool = False):
        self.client = client
        self.calendar = calendar
        self.allow_after_hours = allow_after_hours

    async def get_quotes(self, codes: list[str]) -> dict[str, Quote]:
        raw = await self.client.get_quotes(codes)
        return {
            code: Quote(q["price"], q["price_source"], q.get("name"), q.get("quote_time"))
            for code, q in raw.items()
            if q.get("price")
        }

    async def can_trade(self) -> tuple[bool, str]:
        status = market_status(holidays=await self.calendar.get())
        if status["is_open"]:
            return True, status["message"]
        if self.allow_after_hours:
            return True, status["message"] + "（設定允許非交易時段模擬下單）"
        return False, status["message"]


# ---------------------------------------------------------------------------
# 業務邏輯
# ---------------------------------------------------------------------------

class PaperAccountService:
    def __init__(
        self,
        store: AccountStore,
        prices: PriceProvider,
        rules: AccountRules,
        now: Callable[[], datetime] = now_tpe,
    ):
        self.store = store
        self.prices = prices
        # 委託紀錄上的模式以實際報價來源為準（步驟 10 會依 MODE 切換報價來源）
        self.rules = replace(rules, mode=getattr(prices, "mode", rules.mode))
        self._now = now
        self._lock = asyncio.Lock()  # 同一時間只處理一筆下單，避免重複扣款

    @classmethod
    def default(cls) -> "PaperAccountService":
        client = RealtimeQuoteClient(fetch_json, limiter=SharedRateLimiter(SHARED_LIMITER_PATH))
        return cls(
            store=AccountStore(ACCOUNT_PATH, settings.initial_cash_twd),
            prices=LivePriceProvider(client, HolidayCalendar(fetch_json), settings.allow_after_hours_orders),
            rules=AccountRules(
                allow_odd_lot=settings.allow_odd_lot,
                commission_discount=settings.commission_discount,
            ),
        )

    async def get_account(self) -> dict:
        try:
            state = self.store.load()
            quotes: dict[str, Quote] = {}
            warning = None
            if state["positions"]:
                try:
                    quotes = await self.prices.get_quotes(list(state["positions"]))
                except QuoteError as exc:
                    warning = f"無法取得即時報價，市值以平均成本估算（{exc}）"
            summary = account_summary(state, quotes, self.rules.commission_discount)
            result = {"ok": True, **summary}
            if warning:
                result["warning"] = warning
            return result
        except AccountStoreError as exc:
            return {"ok": False, "error": str(exc)}

    async def place_order(
        self,
        symbol: str,
        side: str,
        shares: int,
        technical_reason: str,
        news_reason: str,
        risk_reason: str,
        risk_check_passed: bool,
        limit_price: float | None = None,
    ) -> dict:
        try:
            code = normalize_symbol(symbol)
        except ValueError as exc:
            return {"ok": False, "status": "rejected", "error": str(exc)}

        req = OrderRequest(
            symbol=code,
            side=str(side).strip().lower(),
            shares=shares,
            technical_reason=technical_reason,
            news_reason=news_reason,
            risk_reason=risk_reason,
            risk_check_passed=risk_check_passed,
            limit_price=limit_price,
        )

        async with self._lock:
            try:
                state = self.store.load()
            except AccountStoreError as exc:
                return {"ok": False, "status": "error", "error": str(exc)}

            name = state["positions"].get(code, {}).get("name")
            suggestion = None
            try:
                validate_request(req, self.rules)       # 不需要報價的檢查先做
                can_trade, message = await self.prices.can_trade()
                if not can_trade:
                    suggestion = "非交易時段無法即時模擬下單，建議切換 replay 模式。"
                    raise OrderRejected(message)
                try:
                    quote = (await self.prices.get_quotes([code])).get(code)
                except QuoteError as exc:
                    suggestion = REPLAY_SUGGESTION
                    raise OrderRejected(str(exc)) from exc
                if quote is None:
                    raise OrderRejected(f"查無 {code} 的報價")
                name = quote.name or name

                work = copy.deepcopy(state)              # 在副本上成交，成功才採用
                fill = execute_order(work, req, quote, self.rules)
                state = work
                order = record_order(state, req, self.rules, self._now(), "filled", fill=fill, name=name)
            except OrderRejected as exc:
                order = record_order(state, req, self.rules, self._now(), "rejected",
                                     reject_reason=str(exc), name=name)
            self.store.save(state)

        result = {"ok": order["status"] == "filled", "status": order["status"], "order": order}
        if order["status"] == "rejected":
            result["error"] = order["reject_reason"]
        if suggestion:
            result["suggestion"] = suggestion
        return result

    async def get_order_history(self, limit: int = 20, symbol: str | None = None, status: str | None = None) -> dict:
        try:
            if not 1 <= limit <= 200:
                raise ValueError("limit 必須介於 1 到 200")
            if status not in (None, "filled", "rejected"):
                raise ValueError("status 只能是 filled 或 rejected")
            code = normalize_symbol(symbol) if symbol else None
            orders = self.store.load()["orders"]
        except (ValueError, AccountStoreError) as exc:
            return {"ok": False, "error": str(exc)}
        if code:
            orders = [o for o in orders if o["symbol"] == code]
        if status:
            orders = [o for o in orders if o["status"] == status]
        return {"ok": True, "count": len(orders[-limit:]), "orders": orders[-limit:]}

    def reset(self, initial_cash: float | None = None) -> dict:
        return self.store.reset(initial_cash)


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

def create_server(service: PaperAccountService | None = None) -> FastMCP:
    svc = service or PaperAccountService.default()
    # include_fastmcp_meta=False：fastmcp 2.x 預設會加 "_fastmcp" metadata，MAF 1.19 不接受此欄位名稱
    mcp = FastMCP(
        include_fastmcp_meta=False,
        name="paper_account",
        instructions=(
            "台股模擬帳戶（paper trading，不連接真實券商）。"
            "成交價由系統查詢即時報價決定；每筆下單都必須附技術面、新聞面、風控理由，且風控必須通過。"
        ),
    )

    @mcp.tool
    async def get_account() -> dict:
        """查詢模擬帳戶：現金、持股明細（股數、平均成本、市價、未實現損益）、總資產、已實現損益、總報酬率。"""
        return await svc.get_account()

    @mcp.tool
    async def place_order(
        symbol: str,
        side: str,
        shares: int,
        technical_reason: str,
        news_reason: str,
        risk_reason: str,
        risk_check_passed: bool,
        limit_price: float | None = None,
    ) -> dict:
        """模擬下單（市價成交，成交價由系統查即時報價，不需提供價格）。
        - symbol：台股代號，例如 "2330"
        - side："buy" 或 "sell"
        - shares：股數，必須是 1000 的倍數（整張）
        - technical_reason / news_reason / risk_reason：技術面、新聞面、風控理由，三者皆必填
        - risk_check_passed：風控 Agent 是否核准；false 一律拒單
        - limit_price：（選填）買進時市價高於此價不成交；賣出時市價低於此價不成交
        回傳 status=filled（成交）或 rejected（拒單，附原因）。"""
        return await svc.place_order(symbol, side, shares, technical_reason, news_reason,
                                     risk_reason, risk_check_passed, limit_price)

    @mcp.tool
    async def get_order_history(limit: int = 20, symbol: str | None = None, status: str | None = None) -> dict:
        """查詢最近的委託紀錄（含成交明細與每筆的理由）。status 可填 "filled" 或 "rejected" 篩選。"""
        return await svc.get_order_history(limit, symbol, status)

    return mcp


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description="模擬帳戶 MCP Server")
    parser.add_argument("--reset", action="store_true", help="重設帳戶（舊檔會備份）後結束")
    parser.add_argument("--cash", type=float, default=None, help="搭配 --reset 指定初始資金")
    args = parser.parse_args()

    if args.reset:
        state = PaperAccountService.default().reset(args.cash)
        print(f"帳戶已重設，初始資金 {state['initial_cash']:,.0f} 元", file=sys.stderr)
        return
    create_server().run(show_banner=False)


if __name__ == "__main__":
    main()
