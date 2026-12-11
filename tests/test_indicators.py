"""tools/indicators.py 單元測試：期望值皆為手算結果。"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from tools import indicators as ind


def s(values):
    return pd.Series(values, dtype=float)


def make_ohlcv(n: int, start: float = 100.0, step: float = 0.5) -> pd.DataFrame:
    """產生 n 根 K 線的假資料：收盤價鋸齒狀上升，方便測試。"""
    idx = pd.date_range("2026-01-01", periods=n, freq="B")
    close = np.array([start + i * step + (1.5 if i % 3 == 0 else -1.0) for i in range(n)])
    return pd.DataFrame(
        {
            "Open": close - 0.3,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.arange(1, n + 1) * 1000,
        },
        index=idx,
    )


# ---------------- 均線 ----------------

def test_sma():
    out = ind.sma(s(range(1, 11)), 3)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(2.0)
    assert out.iloc[-1] == pytest.approx(9.0)


def test_ema():
    # span=3 → alpha=0.5：1, 1.5, 2.25
    out = ind.ema(s([1, 2, 3]), 3)
    assert list(out) == pytest.approx([1.0, 1.5, 2.25])


def test_invalid_period():
    with pytest.raises(ValueError):
        ind.sma(s([1, 2, 3]), 0)


# ---------------- RSI ----------------

def test_rsi_hand_calculated():
    # 漲跌：+1, -1, +2；period=2
    # 第 2 天：avg_gain=0.5, avg_loss=0.5 → 50
    # 第 3 天：avg_gain=(0.5+2)/2=1.25, avg_loss=(0.5+0)/2=0.25 → RS=5 → 83.33
    out = ind.rsi(s([10, 11, 10, 12]), period=2)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(50.0)
    assert out.iloc[3] == pytest.approx(100 - 100 / 6)


def test_rsi_extremes():
    assert ind.rsi(s(range(1, 31)), 14).iloc[-1] == pytest.approx(100.0)
    assert ind.rsi(s(range(30, 0, -1)), 14).iloc[-1] == pytest.approx(0.0)
    assert ind.rsi(s([5] * 30), 14).iloc[-1] == pytest.approx(50.0)


def test_rsi_not_enough_data():
    assert ind.rsi(s([1, 2, 3]), 14).isna().all()


# ---------------- KD ----------------

def test_kd_hand_calculated():
    high = s([10, 11, 12, 12])
    low = s([8, 9, 10, 9])
    close = s([9, 10, 11, 9])
    out = ind.kd(high, low, close, period=3)
    assert out["k"].iloc[:2].isna().all()
    # 第 2 天：RSV=(11-8)/(12-8)*100=75 → K=58.33, D=52.78
    assert out["rsv"].iloc[2] == pytest.approx(75.0)
    assert out["k"].iloc[2] == pytest.approx(50 * 2 / 3 + 75 / 3)
    assert out["d"].iloc[2] == pytest.approx(50 * 2 / 3 + (50 * 2 / 3 + 75 / 3) / 3)
    # 第 3 天：RSV=(9-9)/(12-9)*100=0
    k3 = (50 * 2 / 3 + 75 / 3) * 2 / 3
    assert out["rsv"].iloc[3] == pytest.approx(0.0)
    assert out["k"].iloc[3] == pytest.approx(k3)


def test_kd_flat_price_rsv_is_50():
    flat = s([10] * 5)
    out = ind.kd(flat, flat, flat, period=3)
    assert out["rsv"].iloc[-1] == pytest.approx(50.0)
    assert out["k"].iloc[-1] == pytest.approx(50.0)


# ---------------- MACD ----------------

def test_macd_definition():
    close = s(np.linspace(100, 150, 60))
    out = ind.macd(close)
    assert out.iloc[:25].isna().all().all()
    expected_dif = ind.ema(close, 12) - ind.ema(close, 26)
    assert out["dif"].iloc[-1] == pytest.approx(expected_dif.iloc[-1])
    assert out["hist"].iloc[-1] == pytest.approx(out["dif"].iloc[-1] - out["signal"].iloc[-1])
    assert out["dif"].iloc[-1] > 0  # 上升趨勢快線在上


def test_macd_constant_is_zero():
    out = ind.macd(s([50] * 40))
    assert out["dif"].iloc[-1] == pytest.approx(0.0)
    assert out["hist"].iloc[-1] == pytest.approx(0.0)


def test_macd_invalid_params():
    with pytest.raises(ValueError):
        ind.macd(s([1] * 40), fast=26, slow=12)


# ---------------- 布林通道 ----------------

def test_bollinger_hand_calculated():
    # 1..5：mid=3，母體標準差=√2
    out = ind.bollinger(s([1, 2, 3, 4, 5]), period=5)
    std = math.sqrt(2)
    assert out["mid"].iloc[-1] == pytest.approx(3.0)
    assert out["upper"].iloc[-1] == pytest.approx(3 + 2 * std)
    assert out["lower"].iloc[-1] == pytest.approx(3 - 2 * std)
    assert out["percent_b"].iloc[-1] == pytest.approx((5 - (3 - 2 * std)) / (4 * std))


def test_bollinger_constant_has_no_percent_b():
    out = ind.bollinger(s([10] * 20), period=20)
    assert out["upper"].iloc[-1] == pytest.approx(10.0)
    assert pd.isna(out["percent_b"].iloc[-1])


# ---------------- 交叉 ----------------

def test_crosses():
    assert ind.crossed_above(s([1, 3]), s([2, 2])) is True
    assert ind.crossed_below(s([3, 1]), s([2, 2])) is True
    assert ind.crossed_above(s([3, 4]), s([2, 2])) is False  # 原本就在上方，不算交叉
    assert ind.crossed_above(s([np.nan, 3]), s([2, 2])) is False
    assert ind.crossed_above(s([3]), s([2])) is False


# ---------------- 資料整理與快照 ----------------

def test_normalize_handles_yfinance_columns():
    df = make_ohlcv(5)
    out = ind.normalize_ohlcv(df)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]


def test_normalize_multiindex_columns():
    df = make_ohlcv(5)
    df.columns = pd.MultiIndex.from_product([df.columns, ["2330.TW"]])
    assert "close" in ind.normalize_ohlcv(df).columns


def test_normalize_missing_column():
    with pytest.raises(ValueError):
        ind.normalize_ohlcv(make_ohlcv(5).drop(columns=["Volume"]))


def test_snapshot_full_data_is_json_serializable():
    snap = ind.indicator_snapshot(make_ohlcv(80))
    json.dumps(snap)  # 能轉 JSON 才能透過 MCP 傳給 Agent
    assert snap["bars"] == 80
    assert snap["ma"]["ma60"] is not None
    assert 0 <= snap["rsi14"] <= 100
    assert 0 <= snap["kd"]["k"] <= 100
    assert snap["signals"]["close_above_ma20"] in (True, False)


def test_snapshot_short_data_returns_none():
    snap = ind.indicator_snapshot(make_ohlcv(10))
    json.dumps(snap)
    assert snap["ma"]["ma5"] is not None
    assert snap["ma"]["ma20"] is None
    assert snap["rsi14"] is None
    assert snap["signals"]["close_above_ma20"] is None
    assert snap["signals"]["rsi_overbought"] is False


def test_snapshot_empty_raises():
    with pytest.raises(ValueError):
        ind.indicator_snapshot(make_ohlcv(0))
