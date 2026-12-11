"""技術指標計算（純 Python / pandas，不呼叫任何 LLM）。

核心規則：數字一律由 Python 計算，LLM 只負責解讀。
所有函數輸入 pandas Series / DataFrame，資料不足時回傳 NaN，不會丟例外。

K 線 DataFrame 欄位約定（小寫）：open, high, low, close, volume，
索引為日期，由舊到新排序。yfinance 的大寫欄位可先用 normalize_ohlcv() 轉換。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


# ---------------------------------------------------------------------------
# 資料整理
# ---------------------------------------------------------------------------

def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """把 K 線資料整理成標準格式。

    - 欄位轉小寫（yfinance 為 Open/High/...）
    - yfinance 多層欄位（MultiIndex）只取第一層
    - 依日期排序、移除收盤價缺值的列
    """
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out.columns = [str(c).lower() for c in out.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"K 線資料缺少欄位：{missing}")
    out = out[list(REQUIRED_COLUMNS)].sort_index()
    return out.dropna(subset=["close"])


# ---------------------------------------------------------------------------
# 均線
# ---------------------------------------------------------------------------

def sma(series: pd.Series, period: int) -> pd.Series:
    """簡單移動平均（MA）：最近 period 筆的算術平均。前 period-1 筆為 NaN。"""
    _check_period(period)
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """指數移動平均（EMA）：權重 alpha = 2 / (period + 1)，越新的資料權重越大。

    以第一筆資料為起點遞迴計算（與多數看盤軟體的 MACD 算法一致）。
    """
    _check_period(period)
    return series.ewm(span=period, adjust=False).mean()


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """相對強弱指標（RSI），採 Wilder 平滑法。

    1. 每日漲跌：delta = 今收 - 昨收，漲的部分為 gain，跌的部分為 loss
    2. 第一個平均值 = 前 period 天 gain / loss 的算術平均
    3. 之後：avg = (前一 avg × (period-1) + 今日值) / period
    4. RSI = 100 - 100 / (1 + avg_gain / avg_loss)
    完全沒有下跌時 RSI = 100；完全沒有漲跌時 RSI = 50。
    """
    _check_period(period)
    values = close.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    if len(values) <= period:
        return pd.Series(result, index=close.index)

    delta = np.diff(values)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    avg_gain = gains[:period].mean()
    avg_loss = losses[:period].mean()
    result[period] = _rsi_from_avg(avg_gain, avg_loss)

    for i in range(period + 1, len(values)):
        # delta 比 values 少一筆，所以第 i 天的漲跌是 delta[i-1]
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period
        result[i] = _rsi_from_avg(avg_gain, avg_loss)

    return pd.Series(result, index=close.index)


def _rsi_from_avg(avg_gain: float, avg_loss: float) -> float:
    if avg_gain == 0 and avg_loss == 0:
        return 50.0
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


# ---------------------------------------------------------------------------
# KD（台股常用的隨機指標）
# ---------------------------------------------------------------------------

def kd(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 9,
) -> pd.DataFrame:
    """KD 指標（台股慣用算法），回傳 DataFrame 欄位 rsv, k, d。

    1. RSV = (今收 - 近 period 日最低) / (近 period 日最高 - 近 period 日最低) × 100
       若最高 = 最低（價格完全沒動），RSV 視為 50
    2. K = 前一日 K × 2/3 + 今日 RSV × 1/3
    3. D = 前一日 D × 2/3 + 今日 K × 1/3
    K、D 的初始值為 50，從第 period 天開始有值。
    """
    _check_period(period)
    highest = high.rolling(window=period, min_periods=period).max()
    lowest = low.rolling(window=period, min_periods=period).min()
    price_range = highest - lowest
    rsv = ((close - lowest) / price_range.replace(0, np.nan) * 100).where(
        price_range != 0, 50.0
    )
    rsv = rsv.where(highest.notna())  # 資料不足的天數維持 NaN

    k_values = np.full(len(close), np.nan)
    d_values = np.full(len(close), np.nan)
    prev_k, prev_d = 50.0, 50.0
    for i, r in enumerate(rsv.to_numpy(dtype=float)):
        if math.isnan(r):
            continue
        prev_k = prev_k * 2 / 3 + r / 3
        prev_d = prev_d * 2 / 3 + prev_k / 3
        k_values[i] = prev_k
        d_values[i] = prev_d

    return pd.DataFrame(
        {"rsv": rsv, "k": k_values, "d": d_values}, index=close.index
    )


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------

def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD，回傳 DataFrame 欄位 dif, signal, hist。

    - dif（快線）= EMA(fast) - EMA(slow)
    - signal（慢線，台股稱 MACD 或 DEA）= dif 的 EMA(signal)
    - hist（柱狀體，台股稱 OSC）= dif - signal
    為避免 EMA 起始值失真，前 slow-1 筆設為 NaN。
    """
    if fast >= slow:
        raise ValueError("fast 必須小於 slow")
    dif = ema(close, fast) - ema(close, slow)
    sig = ema(dif, signal)
    hist = dif - sig
    out = pd.DataFrame({"dif": dif, "signal": sig, "hist": hist}, index=close.index)
    out.iloc[: slow - 1] = np.nan
    return out


# ---------------------------------------------------------------------------
# 布林通道
# ---------------------------------------------------------------------------

def bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """布林通道，回傳 DataFrame 欄位 mid, upper, lower, percent_b。

    - mid = MA(period)
    - upper / lower = mid ± num_std × 標準差（母體標準差 ddof=0）
    - percent_b = (收盤 - lower) / (upper - lower)，>1 表示突破上軌，<0 表示跌破下軌
    """
    _check_period(period)
    mid = sma(close, period)
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower).replace(0, np.nan)
    percent_b = (close - lower) / width
    return pd.DataFrame(
        {"mid": mid, "upper": upper, "lower": lower, "percent_b": percent_b},
        index=close.index,
    )


# ---------------------------------------------------------------------------
# 交叉判斷
# ---------------------------------------------------------------------------

def crossed_above(a: pd.Series, b: pd.Series) -> bool:
    """最新一筆是否「黃金交叉」：前一筆 a <= b，最新一筆 a > b。資料不足回傳 False。"""
    return _cross(a, b, above=True)


def crossed_below(a: pd.Series, b: pd.Series) -> bool:
    """最新一筆是否「死亡交叉」：前一筆 a >= b，最新一筆 a < b。資料不足回傳 False。"""
    return _cross(a, b, above=False)


def _cross(a: pd.Series, b: pd.Series, above: bool) -> bool:
    if len(a) < 2 or len(b) < 2:
        return False
    a_prev, a_now = a.iloc[-2], a.iloc[-1]
    b_prev, b_now = b.iloc[-2], b.iloc[-1]
    if any(pd.isna(v) for v in (a_prev, a_now, b_prev, b_now)):
        return False
    if above:
        return bool(a_prev <= b_prev and a_now > b_now)
    return bool(a_prev >= b_prev and a_now < b_now)


# ---------------------------------------------------------------------------
# 指標快照：給 Agent 解讀用
# ---------------------------------------------------------------------------

def indicator_snapshot(df: pd.DataFrame) -> dict:
    """計算最新一根 K 線的所有指標與訊號，回傳可直接轉 JSON 的 dict。

    LLM 只讀這份結果做解讀，不自己計算任何數字。
    資料不足的指標值為 None。
    """
    data = normalize_ohlcv(df)
    if data.empty:
        raise ValueError("K 線資料為空")

    close = data["close"]
    ma5, ma20, ma60 = sma(close, 5), sma(close, 20), sma(close, 60)
    rsi14 = rsi(close, 14)
    kd9 = kd(data["high"], data["low"], close, 9)
    macd_df = macd(close)
    boll = bollinger(close)
    vol_ma5 = sma(data["volume"], 5)

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else None
    change_pct = (
        (last_close - prev_close) / prev_close * 100 if prev_close else None
    )
    rsi_now = _last(rsi14)
    k_now, d_now = _last(kd9["k"]), _last(kd9["d"])
    vol_ma_now = _last(vol_ma5)

    return {
        "date": str(close.index[-1])[:10],
        "bars": len(data),
        "close": _round(last_close),
        "change_pct": _round(change_pct),
        "volume": int(data["volume"].iloc[-1]),
        "volume_ratio_vs_ma5": _round(
            float(data["volume"].iloc[-1]) / vol_ma_now if vol_ma_now else None
        ),
        "ma": {"ma5": _last(ma5), "ma20": _last(ma20), "ma60": _last(ma60)},
        "rsi14": rsi_now,
        "kd": {"k": k_now, "d": d_now},
        "macd": {
            "dif": _last(macd_df["dif"]),
            "signal": _last(macd_df["signal"]),
            "hist": _last(macd_df["hist"]),
        },
        "bollinger": {
            "upper": _last(boll["upper"]),
            "mid": _last(boll["mid"]),
            "lower": _last(boll["lower"]),
            "percent_b": _last(boll["percent_b"]),
        },
        # 以下訊號皆由 Python 判斷，LLM 只負責綜合解讀
        "signals": {
            "close_above_ma20": _compare(last_close, _last(ma20)),
            "ma5_above_ma20": _compare(_last(ma5), _last(ma20)),
            "ma5_cross_up_ma20": crossed_above(ma5, ma20),
            "ma5_cross_down_ma20": crossed_below(ma5, ma20),
            "kd_golden_cross": crossed_above(kd9["k"], kd9["d"]),
            "kd_death_cross": crossed_below(kd9["k"], kd9["d"]),
            "macd_cross_up": crossed_above(macd_df["dif"], macd_df["signal"]),
            "macd_cross_down": crossed_below(macd_df["dif"], macd_df["signal"]),
            "rsi_overbought": rsi_now is not None and rsi_now >= 70,
            "rsi_oversold": rsi_now is not None and rsi_now <= 30,
            "kd_overbought": k_now is not None and k_now >= 80,
            "kd_oversold": k_now is not None and k_now <= 20,
        },
    }


# ---------------------------------------------------------------------------
# 內部工具
# ---------------------------------------------------------------------------

def _check_period(period: int) -> None:
    if not isinstance(period, int) or period <= 0:
        raise ValueError(f"period 必須是正整數，收到 {period!r}")


def _round(value: float | None, digits: int = 2) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(float(value), digits)


def _last(series: pd.Series, digits: int = 2) -> float | None:
    """取最後一筆並四捨五入；NaN 轉成 None（JSON 友善）。"""
    if series.empty:
        return None
    return _round(series.iloc[-1], digits)


def _compare(a: float | None, b: float | None) -> bool | None:
    """a > b；任一方缺值時回傳 None（表示無法判斷）。"""
    if a is None or b is None:
        return None
    return a > b
