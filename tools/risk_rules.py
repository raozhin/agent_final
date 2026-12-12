"""風控規則（純 Python 計算）。

核心規則 1：部位比例、可買股數、損益幅度都由這裡計算，風控 Agent 只負責解讀。
核心規則 3：evaluate_order() 有任何一項硬性規則不通過，就不會發出核准單號，
            交易執行 Agent 也就無法下單——否決權由程式強制執行。

輸入的 summary 為 paper_account 的 account_summary() 結果。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from tools import trading_math as tm


@dataclass(frozen=True)
class RiskRules:
    max_position_pct: float = 0.20        # 單一股票市值上限（占總資產）
    max_total_exposure_pct: float = 0.80  # 全部持股市值上限（占總資產），即至少保留 20% 現金
    stop_loss_pct: float = 8.0            # 虧損達 8% 觸發停損
    take_profit_pct: float = 15.0         # 獲利達 15% 觸發停利
    max_orders_per_day: int = 10          # 每日成交筆數上限
    lot_size: int = tm.LOT_SIZE
    commission_discount: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"rule": name, "passed": bool(passed), "detail": detail}


def _find_position(summary: dict, symbol: str) -> dict | None:
    return next((p for p in summary.get("positions", []) if p["symbol"] == symbol), None)


def position_alerts(summary: dict, rules: RiskRules) -> list[dict]:
    """檢查每檔持股是否觸發停損／停利，回傳提醒清單（用於定期巡檢）。"""
    alerts = []
    for p in summary.get("positions", []):
        pct = round(tm.pnl_pct(p["avg_cost"], p["price"]), 2)
        stop = tm.stop_loss_triggered(p["avg_cost"], p["price"], rules.stop_loss_pct)
        take = tm.take_profit_triggered(p["avg_cost"], p["price"], rules.take_profit_pct)
        alerts.append({
            "symbol": p["symbol"],
            "name": p.get("name"),
            "shares": p["shares"],
            "avg_cost": p["avg_cost"],
            "price": p["price"],
            "price_source": p.get("price_source"),
            "pnl_pct": pct,
            "stop_loss_triggered": stop,
            "take_profit_triggered": take,
            "action_hint": "建議停損賣出" if stop else ("可考慮停利" if take else "續抱觀察"),
        })
    return alerts


def suggest_order_shares(
    summary: dict,
    symbol: str,
    side: str,
    price: float,
    rules: RiskRules,
    target_position_pct: float = 0.10,
) -> dict:
    """建議下單股數（核心規則 1：部位大小由程式計算，不由 LLM 決定）。

    - 買進：目標是讓該股市值達到總資產的 target_position_pct，
      但不超過風控上限（單一個股、總持股比例、現金）；
      若目標不足一張、而風控上限允許，則買一張
    - 加碼（已持有再買）：目標放寬到單一個股上限 max_position_pct
    - 賣出：賣出全部持股
    回傳 {"shares", "reason"}；shares 為 0 表示不建議下單。
    """
    if price <= 0:
        raise ValueError("price 必須大於 0")
    pos = _find_position(summary, symbol)
    held = pos["shares"] if pos else 0
    lot = rules.lot_size

    if side == "sell":
        if held == 0:
            return {"shares": 0, "reason": f"未持有 {symbol}，無法賣出"}
        return {"shares": held, "reason": f"賣出全部持股 {held} 股"}
    if side != "buy":
        raise ValueError("side 必須是 buy 或 sell")

    equity = summary["equity"]
    by_position = tm.position_size(
        equity, summary["cash"], price, rules.max_position_pct, held, lot, rules.commission_discount
    )
    exposure_room = equity * rules.max_total_exposure_pct - summary["market_value"]
    max_allowed = min(by_position, max(0, int(exposure_room // (price * lot)) * lot))

    goal_pct = rules.max_position_pct if held > 0 else target_position_pct   # 已持有：加碼到個股上限
    target_value = equity * goal_pct - held * price
    target = max(0, int(target_value // (price * lot)) * lot)
    if target == 0 and max_allowed >= lot and held == 0:
        target = lot
    shares = min(target, max_allowed)
    if shares == 0:
        reason = (
            f"風控上限內無法再買（一張 {price * lot:,.0f} 元；單一個股上限 {rules.max_position_pct * 100:.0f}% "
            f"約 {equity * rules.max_position_pct:,.0f} 元）" if max_allowed == 0
            else f"已達目標部位 {goal_pct * 100:.0f}%"
        )
    else:
        reason = (f"{'加碼，' if held else ''}目標部位為總資產 {goal_pct * 100:.0f}%（約 {equity * goal_pct:,.0f} 元），"
                  f"風控上限最多 {max_allowed} 股，建議 {shares} 股")
    return {"shares": shares, "reason": reason, "max_allowed": max_allowed}


def evaluate_order(
    summary: dict,
    symbol: str,
    side: str,
    shares: int,
    price: float,
    price_source: str,
    filled_today: int,
    rules: RiskRules,
) -> dict:
    """檢查一筆擬下的單是否符合所有風控規則。

    回傳：
    - passed：是否全部通過（只有 True 才能發核准單號）
    - checks：每條規則的結果與說明（數字皆由程式計算）
    - max_buy_shares：在所有限制下最多還能買幾股（買單才有）
    - warnings：不影響通過與否、但需要注意的事項
    """
    if side not in ("buy", "sell"):
        raise ValueError("side 必須是 buy 或 sell")
    if not isinstance(shares, int) or shares <= 0:
        raise ValueError("shares 必須是正整數")
    if price <= 0:
        raise ValueError("price 必須大於 0")

    equity = summary["equity"]
    cash = summary["cash"]
    pos = _find_position(summary, symbol)
    held = pos["shares"] if pos else 0
    checks: list[dict] = []
    warnings: list[str] = []

    checks.append(_check(
        "每日下單次數",
        filled_today < rules.max_orders_per_day,
        f"今日已成交 {filled_today} 筆，上限 {rules.max_orders_per_day} 筆",
    ))
    if price_source not in ("last_trade", "mid_quote"):
        warnings.append(f"價格來源為 {price_source}，非即時成交價，實際成交價可能不同")

    max_buy_shares = None
    if side == "buy":
        order_value = price * shares
        cost = tm.buy_cost(price, shares, rules.commission_discount)
        new_position_value = held * price + order_value
        new_exposure = summary["market_value"] + order_value
        position_pct = new_position_value / equity * 100
        exposure_pct = new_exposure / equity * 100

        checks.append(_check(
            "現金足夠",
            cost.net <= cash,
            f"需付 {cost.net:,.0f} 元（含手續費 {cost.commission} 元），可用現金 {cash:,.0f} 元",
        ))
        checks.append(_check(
            "單一個股部位上限",
            position_pct <= rules.max_position_pct * 100 + 1e-9,
            f"買進後 {symbol} 占總資產 {position_pct:.2f}%，上限 {rules.max_position_pct * 100:.0f}%",
        ))
        checks.append(_check(
            "總持股比例上限",
            exposure_pct <= rules.max_total_exposure_pct * 100 + 1e-9,
            f"買進後持股總市值占總資產 {exposure_pct:.2f}%，上限 {rules.max_total_exposure_pct * 100:.0f}%",
        ))
        if pos:
            loss_pct = tm.pnl_pct(pos["avg_cost"], price)
            checks.append(_check(
                "禁止攤平虧損部位",
                loss_pct > -rules.stop_loss_pct,
                f"現有持股相對均價 {loss_pct:.2f}%，停損線 -{rules.stop_loss_pct:.0f}%",
            ))

        # 在所有限制下最多可買幾股
        by_position = tm.position_size(
            equity, cash, price, rules.max_position_pct, held, rules.lot_size, rules.commission_discount
        )
        exposure_room = equity * rules.max_total_exposure_pct - summary["market_value"]
        by_exposure = max(0, int(exposure_room // (price * rules.lot_size)) * rules.lot_size)
        max_buy_shares = min(by_position, by_exposure)
    else:
        checks.append(_check(
            "持股足夠",
            shares <= held,
            f"持有 {held} 股，欲賣出 {shares} 股",
        ))
        if pos:
            pct = tm.pnl_pct(pos["avg_cost"], price)
            if tm.stop_loss_triggered(pos["avg_cost"], price, rules.stop_loss_pct):
                warnings.append(f"此持股已觸發停損（{pct:.2f}%），賣出符合停損紀律")
            elif tm.take_profit_triggered(pos["avg_cost"], price, rules.take_profit_pct):
                warnings.append(f"此持股已達停利（{pct:.2f}%）")

    return {
        "passed": all(c["passed"] for c in checks),
        "symbol": symbol,
        "side": side,
        "shares": shares,
        "price": price,
        "price_source": price_source,
        "checks": checks,
        "warnings": warnings,
        "max_buy_shares": max_buy_shares,
        "rules": rules.to_dict(),
    }
