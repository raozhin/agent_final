"""交易相關計算：手續費、證交稅、可買股數、部位大小、成本與損益、停損判斷。

核心規則：數字一律由 Python 計算，LLM 不自行計算金額或股數。
模擬帳戶 MCP Server（步驟 4）與風控 Agent（步驟 6）都會使用這些函數。

台股費用規則（簡化版，現股、非當沖）：
- 手續費：成交金額 × 0.1425% × 折扣，無條件捨去，最低 20 元（買賣都收）
- 證交稅：賣出成交金額 × 0.3%，無條件捨去（只有賣出收）
- 一張 = 1000 股
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

COMMISSION_RATE = 0.001425
MIN_COMMISSION = 20
SELL_TAX_RATE = 0.003
LOT_SIZE = 1000


# ---------------------------------------------------------------------------
# 費用
# ---------------------------------------------------------------------------

def commission(amount: float, discount: float = 1.0) -> int:
    """券商手續費：amount × 0.1425% × discount，無條件捨去，最低 20 元。amount 為 0 時不收。"""
    _check_non_negative(amount, "amount")
    if not 0 < discount <= 1:
        raise ValueError("discount 必須介於 0 到 1 之間（例如 6 折填 0.6）")
    if amount == 0:
        return 0
    return max(MIN_COMMISSION, math.floor(amount * COMMISSION_RATE * discount))


def sell_tax(amount: float) -> int:
    """證券交易稅：賣出金額 × 0.3%，無條件捨去。"""
    _check_non_negative(amount, "amount")
    return math.floor(amount * SELL_TAX_RATE)


@dataclass(frozen=True)
class TradeCost:
    """一筆交易的金額明細（單位：新台幣元）。"""

    side: str          # "buy" 或 "sell"
    price: float
    shares: int
    amount: float      # 成交金額 = price × shares
    commission: int
    tax: int
    net: float         # 買：實付總額（正數）；賣：實收淨額（正數）

    def to_dict(self) -> dict:
        return asdict(self)


def buy_cost(price: float, shares: int, discount: float = 1.0) -> TradeCost:
    """買進實付金額 = 成交金額 + 手續費。"""
    _check_trade(price, shares)
    amount = price * shares
    fee = commission(amount, discount)
    return TradeCost("buy", price, shares, amount, fee, 0, amount + fee)


def sell_proceeds(price: float, shares: int, discount: float = 1.0) -> TradeCost:
    """賣出實收金額 = 成交金額 - 手續費 - 證交稅。"""
    _check_trade(price, shares)
    amount = price * shares
    fee = commission(amount, discount)
    tax = sell_tax(amount)
    return TradeCost("sell", price, shares, amount, fee, tax, amount - fee - tax)


# ---------------------------------------------------------------------------
# 股數與部位大小
# ---------------------------------------------------------------------------

def max_affordable_shares(
    cash: float, price: float, lot_size: int = LOT_SIZE, discount: float = 1.0
) -> int:
    """現金最多能買幾股（含手續費），結果為 lot_size 的整數倍。

    lot_size=1000 表示整張；lot_size=1 表示零股。
    """
    _check_non_negative(cash, "cash")
    if price <= 0:
        raise ValueError("price 必須大於 0")
    lots = int(cash // (price * lot_size))
    # 先用不含手續費的上限估算，再往下調到含手續費也付得起
    while lots > 0 and buy_cost(price, lots * lot_size, discount).net > cash:
        lots -= 1
    return lots * lot_size


def position_size(
    equity: float,
    cash: float,
    price: float,
    max_position_pct: float,
    current_shares: int = 0,
    lot_size: int = LOT_SIZE,
    discount: float = 1.0,
) -> int:
    """在部位上限內，還能再買幾股。

    - equity：帳戶總資產（現金 + 持股市值）
    - max_position_pct：單一股票占總資產上限，例如 0.2 表示 20%
    - current_shares：目前已持有該股的股數
    結果同時受「部位上限」與「現金」限制，取兩者較小值，且為 lot_size 的整數倍。
    """
    if not 0 < max_position_pct <= 1:
        raise ValueError("max_position_pct 必須介於 0 到 1 之間")
    if price <= 0:
        raise ValueError("price 必須大於 0")
    budget = equity * max_position_pct - current_shares * price
    if budget <= 0:
        return 0
    by_limit = int(budget // (price * lot_size)) * lot_size
    by_cash = max_affordable_shares(cash, price, lot_size, discount)
    return min(by_limit, by_cash)


# ---------------------------------------------------------------------------
# 成本與損益
# ---------------------------------------------------------------------------

def new_average_cost(
    old_shares: int, old_avg_cost: float, buy_shares: int, buy_total: float
) -> float:
    """加碼後的平均成本（含手續費）。

    平均成本 = (原持股 × 原均價 + 本次實付總額) / 新總股數
    """
    if old_shares < 0 or buy_shares <= 0:
        raise ValueError("股數不合法")
    total_shares = old_shares + buy_shares
    return (old_shares * old_avg_cost + buy_total) / total_shares


def unrealized_pnl(
    shares: int, avg_cost: float, market_price: float, discount: float = 1.0
) -> dict:
    """未實現損益。

    - gross：(市價 - 均價) × 股數，未扣賣出費用
    - net：假設現在以市價賣出，扣掉手續費與證交稅後的損益（較保守、較真實）
    - net_pct：net 相對於持有成本的百分比
    """
    if shares <= 0:
        return {"market_value": 0.0, "cost_basis": 0.0, "gross": 0.0, "net": 0.0, "net_pct": 0.0}
    cost_basis = shares * avg_cost
    market_value = shares * market_price
    proceeds = sell_proceeds(market_price, shares, discount).net
    net = proceeds - cost_basis
    return {
        "market_value": round(market_value, 2),
        "cost_basis": round(cost_basis, 2),
        "gross": round(market_value - cost_basis, 2),
        "net": round(net, 2),
        "net_pct": round(net / cost_basis * 100, 2),
    }


def realized_pnl(sell: TradeCost, avg_cost: float) -> float:
    """已實現損益 = 賣出實收淨額 - 賣出股數 × 平均成本。"""
    if sell.side != "sell":
        raise ValueError("realized_pnl 只接受賣出交易")
    return round(sell.net - sell.shares * avg_cost, 2)


# ---------------------------------------------------------------------------
# 風控用判斷
# ---------------------------------------------------------------------------

def pnl_pct(avg_cost: float, market_price: float) -> float:
    """以價格計算的漲跌幅（%），不含費用：(市價 - 均價) / 均價 × 100。"""
    if avg_cost <= 0:
        raise ValueError("avg_cost 必須大於 0")
    return (market_price - avg_cost) / avg_cost * 100


def stop_loss_triggered(avg_cost: float, market_price: float, stop_loss_pct: float) -> bool:
    """是否觸發停損：虧損幅度達到 stop_loss_pct（例如 8 表示 -8%）。"""
    if stop_loss_pct <= 0:
        raise ValueError("stop_loss_pct 必須大於 0，例如 8 表示虧 8% 停損")
    return pnl_pct(avg_cost, market_price) <= -stop_loss_pct


def take_profit_triggered(avg_cost: float, market_price: float, take_profit_pct: float) -> bool:
    """是否觸發停利：獲利幅度達到 take_profit_pct（例如 15 表示 +15%）。"""
    if take_profit_pct <= 0:
        raise ValueError("take_profit_pct 必須大於 0")
    return pnl_pct(avg_cost, market_price) >= take_profit_pct


# ---------------------------------------------------------------------------
# 內部檢查
# ---------------------------------------------------------------------------

def _check_non_negative(value: float, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} 不可為負數")


def _check_trade(price: float, shares: int) -> None:
    if price <= 0:
        raise ValueError("price 必須大於 0")
    if not isinstance(shares, int) or shares <= 0:
        raise ValueError("shares 必須是正整數")
