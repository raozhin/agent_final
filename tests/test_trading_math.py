"""tools/trading_math.py 單元測試：期望值皆為手算結果。"""

import pytest

from tools import trading_math as tm


# ---------------- 費用 ----------------

def test_commission():
    assert tm.commission(100_000) == 142          # 142.5 無條件捨去
    assert tm.commission(1_000) == 20             # 1.425 → 最低 20
    assert tm.commission(100_000, discount=0.6) == 85  # 85.5 → 85
    assert tm.commission(0) == 0


def test_commission_invalid():
    with pytest.raises(ValueError):
        tm.commission(-1)
    with pytest.raises(ValueError):
        tm.commission(1000, discount=0)


def test_sell_tax():
    assert tm.sell_tax(100_000) == 300
    assert tm.sell_tax(999) == 2  # 2.997 → 2


def test_buy_cost():
    c = tm.buy_cost(100, 1000)
    assert (c.amount, c.commission, c.tax, c.net) == (100_000, 142, 0, 100_142)


def test_sell_proceeds():
    # 110 × 1000 = 110000；手續費 156.75→156；稅 330；實收 109514
    p = tm.sell_proceeds(110, 1000)
    assert (p.amount, p.commission, p.tax, p.net) == (110_000, 156, 330, 109_514)


def test_trade_invalid():
    with pytest.raises(ValueError):
        tm.buy_cost(0, 1000)
    with pytest.raises(ValueError):
        tm.buy_cost(100, 0)
    with pytest.raises(ValueError):
        tm.buy_cost(100, 1.5)


# ---------------- 股數與部位 ----------------

def test_max_affordable_shares_board_lot():
    assert tm.max_affordable_shares(100_142, 100) == 1000   # 剛好付得起一張
    assert tm.max_affordable_shares(100_141, 100) == 0      # 差 1 元
    assert tm.max_affordable_shares(1_000_000, 100) == 9000  # 10 張需 1,001,425


def test_max_affordable_shares_odd_lot():
    # 4992 股：499200 + 711 = 499911 ≤ 500000；4993 股：499300 + 711 = 500011 > 500000
    assert tm.max_affordable_shares(500_000, 100, lot_size=1) == 4992


def test_position_size_limited_by_pct():
    # 總資產 100 萬、上限 20% → 20 萬 → 2 張
    assert tm.position_size(1_000_000, 1_000_000, 100, 0.2) == 2000


def test_position_size_existing_holding():
    # 已持有 1500 股（15 萬），上限 20 萬 → 剩 5 萬，不足一張
    assert tm.position_size(1_000_000, 850_000, 100, 0.2, current_shares=1500) == 0
    # 零股模式可以買 500 股
    assert tm.position_size(1_000_000, 850_000, 100, 0.2, current_shares=1500, lot_size=1) == 500


def test_position_size_limited_by_cash():
    # 部位上限允許 5 張，但現金只夠 1 張
    assert tm.position_size(1_000_000, 150_000, 100, 0.5) == 1000


def test_position_size_invalid_pct():
    with pytest.raises(ValueError):
        tm.position_size(1_000_000, 1_000_000, 100, 1.5)


# ---------------- 成本與損益 ----------------

def test_new_average_cost():
    # 原 1000 股均價 100.142，再花 110157 買 1000 股 → (100142 + 110157) / 2000
    assert tm.new_average_cost(1000, 100.142, 1000, 110_157) == pytest.approx(105.1495)
    assert tm.new_average_cost(0, 0, 1000, 100_142) == pytest.approx(100.142)


def test_unrealized_pnl():
    r = tm.unrealized_pnl(1000, 100.142, 110)
    assert r["market_value"] == 110_000
    assert r["cost_basis"] == pytest.approx(100_142)
    assert r["gross"] == pytest.approx(9_858)
    assert r["net"] == pytest.approx(9_372)      # 109514 - 100142
    assert r["net_pct"] == pytest.approx(9.36)


def test_unrealized_pnl_no_position():
    assert tm.unrealized_pnl(0, 0, 100)["net"] == 0.0


def test_realized_pnl():
    sell = tm.sell_proceeds(110, 1000)
    assert tm.realized_pnl(sell, 100.142) == pytest.approx(9_372)
    with pytest.raises(ValueError):
        tm.realized_pnl(tm.buy_cost(110, 1000), 100)


# ---------------- 停損停利 ----------------

def test_stop_loss():
    assert tm.stop_loss_triggered(100, 92, 8) is True     # -8%
    assert tm.stop_loss_triggered(100, 92.1, 8) is False  # -7.9%
    with pytest.raises(ValueError):
        tm.stop_loss_triggered(100, 90, -8)


def test_take_profit():
    assert tm.take_profit_triggered(100, 115, 15) is True
    assert tm.take_profit_triggered(100, 114.9, 15) is False


def test_pnl_pct():
    assert tm.pnl_pct(100, 105) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        tm.pnl_pct(0, 105)
