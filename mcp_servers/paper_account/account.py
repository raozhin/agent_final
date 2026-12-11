"""模擬帳戶的下單與損益邏輯（純計算，不做網路請求）。

所有金額都用 tools/trading_math.py 計算，LLM 不參與任何數字運算。

下單檢查順序（任何一項不通過就拒單，且拒單也會記錄）：
1. 買賣方向、股數格式
2. 三種理由（技術面、新聞面、風控）都必須填寫 → 核心規則 2
3. 風控必須通過 → 核心規則 3（風控 Agent 有否決權）
4. 股數必須是整張（除非開放零股）
5. 限價檢查（有填限價時）
6. 買進：現金足夠；賣出：持股足夠
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from tools import trading_math as tm


class OrderRejected(Exception):
    """下單被拒絕（原因寫在訊息中）。"""


@dataclass
class OrderRequest:
    symbol: str
    side: str                    # "buy" 或 "sell"
    shares: int
    technical_reason: str
    news_reason: str
    risk_reason: str
    risk_check_passed: bool
    limit_price: float | None = None


@dataclass
class Quote:
    """成交依據的報價（由程式查詢，不是 LLM 提供）。"""

    price: float
    price_source: str
    name: str | None = None
    quote_time: str | None = None


@dataclass
class AccountRules:
    lot_size: int = tm.LOT_SIZE
    allow_odd_lot: bool = False
    commission_discount: float = 1.0
    mode: str = "live"


def validate_request(req: OrderRequest, rules: AccountRules) -> None:
    """不需要報價就能檢查的項目；不通過丟出 OrderRejected。"""
    if req.side not in ("buy", "sell"):
        raise OrderRejected(f"side 必須是 buy 或 sell，收到 {req.side!r}")
    if not isinstance(req.shares, int) or req.shares <= 0:
        raise OrderRejected("shares 必須是正整數")
    missing = [
        label
        for label, text in (
            ("技術面理由", req.technical_reason),
            ("新聞面理由", req.news_reason),
            ("風控理由", req.risk_reason),
        )
        if not str(text or "").strip()
    ]
    if missing:
        raise OrderRejected(f"每筆交易都必須附理由，缺少：{'、'.join(missing)}")
    if req.risk_check_passed is not True:
        raise OrderRejected(f"風控未通過，依規定不得下單（風控意見：{req.risk_reason}）")
    if not rules.allow_odd_lot and req.shares % rules.lot_size != 0:
        raise OrderRejected(f"只能以整張（{rules.lot_size} 股的倍數）下單，收到 {req.shares} 股")
    if req.limit_price is not None and req.limit_price <= 0:
        raise OrderRejected("limit_price 必須大於 0")


def execute_order(state: dict, req: OrderRequest, quote: Quote, rules: AccountRules) -> dict:
    """依報價成交並更新 state（直接修改傳入的 dict），回傳成交明細。

    不通過檢查時丟出 OrderRejected，state 不會被修改。
    """
    validate_request(req, rules)
    price = quote.price
    if price is None or price <= 0:
        raise OrderRejected("取得的報價無效，無法成交")

    if req.limit_price is not None:
        if req.side == "buy" and price > req.limit_price:
            raise OrderRejected(f"市價 {price} 高於買進限價 {req.limit_price}，不成交")
        if req.side == "sell" and price < req.limit_price:
            raise OrderRejected(f"市價 {price} 低於賣出限價 {req.limit_price}，不成交")

    positions = state["positions"]
    pos = positions.get(req.symbol)
    held = pos["shares"] if pos else 0
    realized = None

    if req.side == "buy":
        cost = tm.buy_cost(price, req.shares, rules.commission_discount)
        if cost.net > state["cash"]:
            raise OrderRejected(
                f"現金不足：需要 {cost.net:,.0f} 元（含手續費 {cost.commission} 元），可用現金 {state['cash']:,.0f} 元"
            )
        avg = tm.new_average_cost(held, pos["avg_cost"] if pos else 0.0, req.shares, cost.net)
        state["cash"] = round(state["cash"] - cost.net, 2)
        positions[req.symbol] = {
            "name": quote.name or (pos or {}).get("name"),
            "shares": held + req.shares,
            "avg_cost": round(avg, 4),
        }
    else:
        if req.shares > held:
            raise OrderRejected(f"持股不足：持有 {held} 股，欲賣出 {req.shares} 股")
        cost = tm.sell_proceeds(price, req.shares, rules.commission_discount)
        realized = tm.realized_pnl(cost, pos["avg_cost"])
        state["cash"] = round(state["cash"] + cost.net, 2)
        state["realized_pnl"] = round(state["realized_pnl"] + realized, 2)
        remaining = held - req.shares
        if remaining == 0:
            del positions[req.symbol]
        else:
            pos["shares"] = remaining  # 賣出不改變平均成本

    return {
        "price": price,
        "price_source": quote.price_source,
        "quote_time": quote.quote_time,
        "amount": cost.amount,
        "commission": cost.commission,
        "tax": cost.tax,
        "net": cost.net,
        "realized_pnl": realized,
        "cash_after": state["cash"],
        "position_after": positions.get(req.symbol, {}).get("shares", 0),
    }


def record_order(
    state: dict,
    req: OrderRequest,
    rules: AccountRules,
    now: datetime,
    status: str,
    fill: dict | None = None,
    reject_reason: str | None = None,
    name: str | None = None,
) -> dict:
    """把委託（成交或拒絕）寫入 state["orders"]，回傳該筆紀錄。"""
    seq = len(state["orders"]) + 1
    order = {
        "id": f"{now.strftime('%Y%m%d-%H%M%S')}-{seq:04d}",
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": rules.mode,
        "status": status,               # filled 或 rejected
        "symbol": req.symbol,
        "name": name,
        "side": req.side,
        "shares": req.shares,
        "limit_price": req.limit_price,
        # 核心規則 2：每筆交易都記錄依據
        "reasons": {
            "technical": req.technical_reason,
            "news": req.news_reason,
            "risk": req.risk_reason,
            "risk_check_passed": req.risk_check_passed,
        },
        "fill": fill,
        "reject_reason": reject_reason,
    }
    state["orders"].append(order)
    return order


def account_summary(state: dict, quotes: dict[str, Quote | None], discount: float = 1.0) -> dict:
    """帳戶總覽：現金、各持股市值與未實現損益、總資產、報酬率。

    quotes 中沒有報價的持股，以平均成本估算市值並標註 price_source="avg_cost"。
    """
    positions = []
    market_value_total = 0.0
    for code, pos in sorted(state["positions"].items()):
        q = quotes.get(code)
        if q is not None and q.price:
            price, source = q.price, q.price_source
        else:
            price, source = pos["avg_cost"], "avg_cost"
        pnl = tm.unrealized_pnl(pos["shares"], pos["avg_cost"], price, discount)
        market_value_total += pnl["market_value"]
        positions.append(
            {
                "symbol": code,
                "name": pos.get("name"),
                "shares": pos["shares"],
                "avg_cost": pos["avg_cost"],
                "price": price,
                "price_source": source,
                **pnl,
            }
        )
    equity = state["cash"] + market_value_total
    initial = state["initial_cash"]
    return {
        "initial_cash": initial,
        "cash": state["cash"],
        "market_value": round(market_value_total, 2),
        "equity": round(equity, 2),
        "realized_pnl": state["realized_pnl"],
        "unrealized_pnl_net": round(sum(p["net"] for p in positions), 2),
        "total_return_pct": round((equity - initial) / initial * 100, 2),
        "positions": positions,
        "filled_orders": sum(1 for o in state["orders"] if o["status"] == "filled"),
        "rejected_orders": sum(1 for o in state["orders"] if o["status"] == "rejected"),
    }
