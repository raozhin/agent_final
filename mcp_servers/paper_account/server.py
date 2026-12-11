"""模擬帳戶 MCP Server（FastMCP，stdio）——只做模擬交易，絕不連接真實券商。

啟動方式（在專案根目錄）：
    python -m mcp_servers.paper_account.server
重設帳戶（會先備份舊檔，不開放給 Agent）：
    python -m mcp_servers.paper_account.server --reset

提供的工具（各 Agent 以 allowed_tools 限制只能用其中一部分）：
- get_account：現金、持股、市值、未實現／已實現損益、報酬率
- get_order_history：委託紀錄（含每筆的理由與風控核准內容）
- check_order_risk：【風控 Agent 專用】以程式檢查風控規則，全部通過才發出核准單號
- check_positions_risk：【風控 Agent 專用】巡檢持股是否觸發停損／停利
- place_order：【交易執行 Agent 專用】憑核准單號模擬下單，成交價由程式查即時報價

注意：stdio 模式下 stdout 是 MCP 通訊管道，不可 print，記錄一律寫到 stderr。
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import logging
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastmcp import FastMCP  # noqa: E402

from config import account_path, settings  # noqa: E402
from mcp_servers.paper_account.account import (  # noqa: E402
    AccountRules,
    OrderRejected,
    OrderRequest,
    Quote,
    account_summary,
    execute_order,
    filled_orders_on,
    find_valid_approval,
    issue_approval,
    recheck_risk_at_fill,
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
from tools.risk_rules import RiskRules, evaluate_order, position_alerts, suggest_order_shares  # noqa: E402
from mcp_servers.twstock_data.replay import ReplayQuoteClient, replay_market_status  # noqa: E402
from mcp_servers.twstock_data.replay import default_data as default_replay_data  # noqa: E402

logger = logging.getLogger("paper_account")

REPLAY_SUGGESTION = "即時報價暫時無法取得，建議切換 replay（歷史回放）模式。"


# ---------------------------------------------------------------------------
# 報價來源
# ---------------------------------------------------------------------------

class PriceProvider(Protocol):
    """成交價來源的介面；步驟 10 的回放模式會提供另一個實作。"""

    mode: str  # 記錄在每筆委託上，標示成交價來自 live 或 replay

    async def get_quotes(self, codes: list[str]) -> dict[str, Quote]: ...

    async def can_trade(self) -> tuple[bool, str]: ...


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


class ReplayPriceProvider:
    """回放模式：以回放日的收盤價成交；回放日一律視為可交易（模擬收盤時點）。"""

    mode = "replay"

    def __init__(self, data):
        self.data = data
        self.client = ReplayQuoteClient(data)

    async def get_quotes(self, codes: list[str]) -> dict[str, Quote]:
        raw = await self.client.get_quotes(codes)
        return {code: Quote(q["price"], q["price_source"], q.get("name"), q.get("quote_time"))
                for code, q in raw.items() if q.get("price")}

    async def can_trade(self) -> tuple[bool, str]:
        status = replay_market_status(self.data)
        return status["ok"], status["message"]

    def replay_date(self):
        return self.data.current_date()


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
        self._lock = asyncio.Lock()  # 同一 process 內一次只處理一筆；跨 process 由 store.locked() 負責

    @classmethod
    def default(cls) -> "PaperAccountService":
        """依設定的模式建立：live 用即時報價；replay 用回放資料、回放日期與獨立的帳戶檔。"""
        if settings.mode == "replay":
            data = default_replay_data()
            prices = ReplayPriceProvider(data)
            now = data.now
        else:
            client = RealtimeQuoteClient(fetch_json, limiter=SharedRateLimiter(SHARED_LIMITER_PATH))
            prices = LivePriceProvider(client, HolidayCalendar(fetch_json), settings.allow_after_hours_orders)
            now = now_tpe
        return cls(
            now=now,
            store=AccountStore(account_path(), settings.initial_cash_twd),
            prices=prices,
            rules=AccountRules(
                allow_odd_lot=settings.allow_odd_lot,
                commission_discount=settings.commission_discount,
                approval_ttl_minutes=settings.risk_approval_ttl_min,
                target_position_pct=settings.target_position_pct,
                risk=RiskRules(
                    max_position_pct=settings.max_position_pct,
                    max_total_exposure_pct=settings.max_total_exposure_pct,
                    stop_loss_pct=settings.stop_loss_pct,
                    take_profit_pct=settings.take_profit_pct,
                    max_orders_per_day=settings.max_orders_per_day,
                    lot_size=1 if settings.allow_odd_lot else 1000,
                    commission_discount=settings.commission_discount,
                ),
            ),
        )

    # ---------------- 查詢 ----------------

    async def _quotes_for(self, codes: list[str]) -> tuple[dict[str, Quote], str | None]:
        """盡量取得報價；失敗時回傳空 dict 與警告訊息（市值改以均價估算）。"""
        if not codes:
            return {}, None
        try:
            return await self.prices.get_quotes(codes), None
        except QuoteError as exc:
            return {}, f"無法取得即時報價，市值以平均成本估算（{exc}）"

    async def get_account(self) -> dict:
        try:
            state = self.store.load()
        except AccountStoreError as exc:
            return {"ok": False, "error": str(exc)}
        quotes, warning = await self._quotes_for(list(state["positions"]))
        result = {"ok": True, **account_summary(state, quotes, self.rules.commission_discount)}
        if warning:
            result["warning"] = warning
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

    # ---------------- 風控 ----------------

    async def check_order_risk(self, symbol: str, side: str, shares: int) -> dict:
        """以程式檢查風控規則；全部通過才發出核准單號（存入帳戶檔）。"""
        try:
            code = normalize_symbol(symbol)
            side = str(side).strip().lower()
            async with self._lock, self.store.locked():
                state = self.store.load()
                quotes, warning = await self._quotes_for(sorted({code, *state["positions"]}))
                quote = quotes.get(code)
                if quote is None:
                    return {"ok": False, "passed": False,
                            "error": warning or f"查無 {code} 的報價，無法進行風控檢查",
                            "suggestion": REPLAY_SUGGESTION if warning else "請確認股票代號。"}
                now = self._now()
                summary = account_summary(state, quotes, self.rules.commission_discount)
                result = evaluate_order(summary, code, side, shares, quote.price, quote.price_source,
                                        filled_orders_on(state, now), self.rules.risk)
                if not self.rules.allow_odd_lot and shares % self.rules.lot_size != 0:
                    result["checks"].append({"rule": "整張交易", "passed": False,
                                             "detail": f"{shares} 股不是 {self.rules.lot_size} 股的倍數"})
                    result["passed"] = False
                can_trade, message = await self.prices.can_trade()
                if not can_trade:
                    result["warnings"].append(f"{message}（目前即使核准也無法成交）")
                result.update(ok=True, name=quote.name, equity=summary["equity"], cash=summary["cash"])
                if result["passed"]:
                    approval = issue_approval(state, result, now, self.rules.approval_ttl_minutes)
                    self.store.save(state)
                    result["approval_id"] = approval["id"]
                    result["approval_expires_at"] = approval["expires_at"]
                else:
                    result["approval_id"] = None
                return result
        except ValueError as exc:
            return {"ok": False, "passed": False, "error": str(exc)}
        except AccountStoreError as exc:
            return {"ok": False, "passed": False, "error": str(exc)}

    async def check_positions_risk(self) -> dict:
        """巡檢所有持股的停損／停利狀態。"""
        try:
            state = self.store.load()
        except AccountStoreError as exc:
            return {"ok": False, "error": str(exc)}
        quotes, warning = await self._quotes_for(list(state["positions"]))
        summary = account_summary(state, quotes, self.rules.commission_discount)
        result = {
            "ok": True,
            "stop_loss_pct": self.rules.risk.stop_loss_pct,
            "take_profit_pct": self.rules.risk.take_profit_pct,
            "positions": position_alerts(summary, self.rules.risk),
        }
        if warning:
            result["warning"] = warning
        return result

    async def lookup_name(self, symbol: str) -> str | None:
        """查股票名稱（報價有快取）；查不到回傳 None，不影響流程。"""
        try:
            code = normalize_symbol(symbol)
        except ValueError:
            return None
        quotes, _ = await self._quotes_for([code])
        q = quotes.get(code)
        return q.name if q else None

    async def suggest_order_size(self, symbol: str, side: str) -> dict:
        """建議下單股數（由程式計算）；給協調流程使用，不開放給 LLM 自行決定股數。"""
        try:
            code = normalize_symbol(symbol)
            state = self.store.load()
        except (ValueError, AccountStoreError) as exc:
            return {"ok": False, "error": str(exc)}
        quotes, warning = await self._quotes_for(sorted({code, *state["positions"]}))
        quote = quotes.get(code)
        if quote is None:
            return {"ok": False, "error": warning or f"查無 {code} 的報價", "suggestion": REPLAY_SUGGESTION}
        summary = account_summary(state, quotes, self.rules.commission_discount)
        try:
            size = suggest_order_shares(summary, code, side, quote.price, self.rules.risk,
                                        self.rules.target_position_pct)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "symbol": code, "name": quote.name, "side": side, "price": quote.price,
                "price_source": quote.price_source, **size}

    # ---------------- 下單 ----------------

    async def place_order(
        self,
        symbol: str,
        side: str,
        shares: int,
        technical_reason: str,
        news_reason: str,
        risk_approval_id: str,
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
            risk_approval_id=risk_approval_id,
            limit_price=limit_price,
        )

        async with self._lock, self.store.locked():
            try:
                state = self.store.load()
            except AccountStoreError as exc:
                return {"ok": False, "status": "error", "error": str(exc)}

            name = state["positions"].get(code, {}).get("name")
            suggestion = None
            approval = None
            now = self._now()
            try:
                validate_request(req, self.rules)              # 不需要報價的檢查先做
                approval = find_valid_approval(state, req, now)  # 核心規則 3：沒有有效核准就不下單
                can_trade, message = await self.prices.can_trade()
                if not can_trade:
                    suggestion = "非交易時段無法即時模擬下單，建議切換 replay 模式。"
                    raise OrderRejected(message)
                try:
                    quotes = await self.prices.get_quotes(sorted({code, *state["positions"]}))
                except QuoteError as exc:
                    suggestion = REPLAY_SUGGESTION
                    raise OrderRejected(str(exc)) from exc
                quote = quotes.get(code)
                if quote is None:
                    raise OrderRejected(f"查無 {code} 的報價")
                name = quote.name or name

                recheck_risk_at_fill(state, req, quote, quotes, self.rules, now)
                work = copy.deepcopy(state)                    # 在副本上成交，成功才採用
                fill = execute_order(work, req, quote, self.rules)
                state = work
                order = record_order(state, req, self.rules, now, "filled", fill=fill, name=name, approval=approval)
                # 標記核准單號已使用，避免重複下單
                next(a for a in state["risk_approvals"] if a["id"] == approval["id"])["used_by_order"] = order["id"]
            except OrderRejected as exc:
                order = record_order(state, req, self.rules, now, "rejected",
                                     reject_reason=str(exc), name=name, approval=approval)
            self.store.save(state)

        result = {"ok": order["status"] == "filled", "status": order["status"], "order": order}
        if order["status"] == "rejected":
            result["error"] = order["reject_reason"]
        if suggestion:
            result["suggestion"] = suggestion
        return result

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
            "下單前必須先由風控檢查取得核准單號；成交價由系統查詢即時報價決定。"
        ),
    )

    @mcp.tool
    async def get_account() -> dict:
        """查詢模擬帳戶：現金、持股明細（股數、平均成本、市價、未實現損益）、總資產、已實現損益、總報酬率。"""
        return await svc.get_account()

    @mcp.tool
    async def get_order_history(limit: int = 20, symbol: str | None = None, status: str | None = None) -> dict:
        """查詢最近的委託紀錄（含成交明細、理由與風控核准內容）。status 可填 "filled" 或 "rejected" 篩選。"""
        return await svc.get_order_history(limit, symbol, status)

    @mcp.tool
    async def check_order_risk(symbol: str, side: str, shares: int) -> dict:
        """風控檢查一筆擬下的單（由程式計算部位比例、現金、每日次數、禁止攤平等規則）。
        - side："buy" 或 "sell"；shares：股數（1000 的倍數）
        全部通過時回傳 approval_id（核准單號，10 分鐘內有效），交易執行時必須出示；
        未通過時 approval_id 為 null，並在 checks 列出未通過的規則；買單會附 max_buy_shares（最多可買股數）。"""
        return await svc.check_order_risk(symbol, side, shares)

    @mcp.tool
    async def check_positions_risk() -> dict:
        """巡檢所有持股：損益百分比、是否觸發停損或停利（由程式計算）。"""
        return await svc.check_positions_risk()

    @mcp.tool
    async def place_order(
        symbol: str,
        side: str,
        shares: int,
        technical_reason: str,
        news_reason: str,
        risk_approval_id: str,
        limit_price: float | None = None,
    ) -> dict:
        """模擬下單（市價成交，成交價由系統查即時報價，不需提供價格）。
        - symbol：台股代號，例如 "2330"；side："buy" 或 "sell"
        - shares：股數，1000 的倍數，且不可超過風控核准的股數
        - technical_reason / news_reason：技術面、新聞面理由（必填）
        - risk_approval_id：風控檢查發出的核准單號（必填，不可自行編造）
        - limit_price：（選填）買進時市價高於此價不成交；賣出時市價低於此價不成交
        回傳 status=filled（成交）或 rejected（拒單，附原因）。"""
        return await svc.place_order(symbol, side, shares, technical_reason, news_reason,
                                     risk_approval_id, limit_price)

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
