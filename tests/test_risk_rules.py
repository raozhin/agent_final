"""tools/risk_rules.py 單元測試（數字皆為手算）。"""

import pytest

from tools.risk_rules import RiskRules, evaluate_order, position_alerts


def summary(cash=1_000_000, positions=()):
    positions = list(positions)
    mv = sum(p["shares"] * p["price"] for p in positions)
    return {"cash": cash, "market_value": mv, "equity": cash + mv, "positions": positions}


def pos(symbol="2330", shares=1000, avg_cost=100.0, price=100.0):
    return {"symbol": symbol, "name": "x", "shares": shares, "avg_cost": avg_cost, "price": price,
            "price_source": "last_trade"}


def failed(result):
    return [c["rule"] for c in result["checks"] if not c["passed"]]


def test_buy_within_limits():
    r = evaluate_order(summary(), "2330", "buy", 2000, 100, "last_trade", 0, RiskRules())
    assert r["passed"] and failed(r) == []
    assert r["max_buy_shares"] == 2000  # 100 萬 × 20% = 20 萬 → 2 張


def test_buy_exceeds_position_limit():
    r = evaluate_order(summary(), "2330", "buy", 3000, 100, "last_trade", 0, RiskRules())
    assert not r["passed"] and failed(r) == ["單一個股部位上限"]
    assert "30.00%" in r["checks"][2]["detail"]


def test_existing_position_counts_toward_limit():
    # 已有 1000 股 @100（10 萬），總資產 100 萬；再買 2000 股 → 30 萬 = 30%
    s = summary(cash=900_000, positions=[pos()])
    r = evaluate_order(s, "2330", "buy", 2000, 100, "last_trade", 0, RiskRules())
    assert "單一個股部位上限" in failed(r)
    assert r["max_buy_shares"] == 1000


def test_total_exposure_limit():
    # 已有 4 檔各 19 萬（76%），現金 24 萬；再買 1 張 100 元的新股票 → 86% > 80%
    held = [pos(str(1000 + i), 1000, 190, 190) for i in range(4)]
    s = summary(cash=240_000, positions=held)
    r = evaluate_order(s, "2330", "buy", 1000, 100, "last_trade", 0, RiskRules())
    assert failed(r) == ["總持股比例上限"]
    assert r["max_buy_shares"] == 0  # 剩 4 萬額度，不足一張


def test_insufficient_cash():
    r = evaluate_order(summary(cash=50_000), "2330", "buy", 1000, 100, "last_trade", 0,
                       RiskRules(max_position_pct=1.0, max_total_exposure_pct=1.0))
    assert "現金足夠" in failed(r)


def test_no_averaging_down_on_stop_loss_position():
    # 均價 100、現價 90（-10%），停損線 -8% → 禁止加碼
    s = summary(cash=910_000, positions=[pos(price=90)])
    r = evaluate_order(s, "2330", "buy", 1000, 90, "last_trade", 0, RiskRules())
    assert "禁止攤平虧損部位" in failed(r)


def test_daily_limit():
    r = evaluate_order(summary(), "2330", "buy", 1000, 100, "last_trade", 10, RiskRules())
    assert failed(r) == ["每日下單次數"]


def test_stale_price_warning():
    r = evaluate_order(summary(), "2330", "buy", 1000, 100, "prev_close", 0, RiskRules())
    assert r["passed"] and r["warnings"]


def test_sell_checks():
    s = summary(cash=900_000, positions=[pos(price=91)])
    r = evaluate_order(s, "2330", "sell", 1000, 91, "last_trade", 0, RiskRules())
    assert r["passed"] and any("停損" in w for w in r["warnings"])
    r = evaluate_order(s, "2330", "sell", 2000, 91, "last_trade", 0, RiskRules())
    assert failed(r) == ["持股足夠"]


@pytest.mark.parametrize("bad", [dict(side="short"), dict(shares=0), dict(price=0)])
def test_invalid_input(bad):
    args = dict(side="buy", shares=1000, price=100)
    args.update(bad)
    with pytest.raises(ValueError):
        evaluate_order(summary(), "2330", args["side"], args["shares"], args["price"], "last_trade", 0, RiskRules())


def test_position_alerts():
    s = summary(positions=[pos("2330", price=91), pos("2317", price=116), pos("2454", price=101)])
    alerts = {a["symbol"]: a for a in position_alerts(s, RiskRules())}
    assert alerts["2330"]["stop_loss_triggered"] and alerts["2330"]["pnl_pct"] == -9.0
    assert alerts["2317"]["take_profit_triggered"] and alerts["2317"]["action_hint"] == "可考慮停利"
    assert alerts["2454"]["action_hint"] == "續抱觀察"


def test_suggest_shares_first_buy_then_add_up_to_cap():
    from tools.risk_rules import suggest_order_shares

    rules = RiskRules(max_position_pct=0.25, max_total_exposure_pct=0.9, lot_size=1)
    first = suggest_order_shares(summary(), "2330", "buy", 100.0, rules, target_position_pct=0.15)
    assert first["shares"] == 1500                                   # 100 萬 × 15% ÷ 100 元
    held = summary(cash=850_000, positions=[pos(shares=1500)])
    add = suggest_order_shares(held, "2330", "buy", 100.0, rules, target_position_pct=0.15)
    assert 990 <= add["shares"] <= 1000 and add["reason"].startswith("加碼")   # 加碼到約 25%（扣手續費）
    full = summary(cash=750_000, positions=[pos(shares=2500)])
    assert suggest_order_shares(full, "2330", "buy", 100.0, rules, 0.15)["shares"] == 0
