"""自動模式的選股篩選（純 Python 計算，LLM 只負責從結果中挑選）。

1. universe_from_daily：從證交所盤後資料挑出流動性好的普通股（依成交金額排序取前 N 檔）
2. score_snapshot：依技術指標訊號給分（多方訊號加分、空方／過熱訊號扣分）
3. build_candidates：把觀察清單、持股、篩選結果合併成候選表，交給選股 Agent
"""

from __future__ import annotations

import re

_COMMON_STOCK = re.compile(r"^[1-9]\d{3}$")   # 四碼、非 0 開頭：普通股（排除 ETF、權證）

BULL_SIGNALS = ("close_above_ma20", "ma5_above_ma20", "ma5_cross_up_ma20", "kd_golden_cross", "macd_cross_up")
BEAR_SIGNALS = ("ma5_cross_down_ma20", "kd_death_cross", "macd_cross_down", "rsi_overbought", "kd_overbought")


def universe_from_daily(rows: list[dict], top_n: int = 20, min_price: float = 10.0) -> list[dict]:
    """盤後資料 → 依成交金額排序的前 N 檔普通股。"""
    ok = [r for r in rows
          if r.get("symbol") and _COMMON_STOCK.match(str(r["symbol"]))
          and (r.get("close") or 0) >= min_price and r.get("trade_value")]
    ok.sort(key=lambda r: r["trade_value"], reverse=True)
    return ok[:top_n]


def score_snapshot(snapshot: dict) -> int:
    """技術面分數：多方訊號 +1、空方或過熱訊號 −1（只是排序用，不是買賣依據）。"""
    sig = snapshot.get("signals") or {}
    return sum(1 for k in BULL_SIGNALS if sig.get(k)) - sum(1 for k in BEAR_SIGNALS if sig.get(k))


def candidate_row(symbol: str, name: str | None, snapshot: dict | None, sources: list[str],
                  position: dict | None = None) -> dict:
    """候選表的一列（數字都直接取自 Python 計算結果）。"""
    row = {"symbol": symbol, "name": name, "sources": sources}
    if snapshot:
        sig = snapshot.get("signals") or {}
        row.update(
            close=snapshot.get("close"),
            change_pct=snapshot.get("change_pct"),
            rsi14=snapshot.get("rsi14"),
            volume_ratio_vs_ma5=snapshot.get("volume_ratio_vs_ma5"),
            score=score_snapshot(snapshot),
            signals=[k for k, v in sig.items() if v],
        )
    else:
        row.update(score=None, signals=[], note="無法取得技術指標")
    if position:
        row["holding"] = {"shares": position["shares"], "avg_cost": position["avg_cost"],
                          "pnl_pct": position["pnl_pct"]}
    return row


def affordable(price: float | None, equity: float, max_position_pct: float, lot_size: int) -> bool:
    """一個交易單位（一張）的金額是否在單一個股上限內；買不起的股票分析了也無法下單。"""
    if not price or equity <= 0:
        return True                      # 沒有價格資料時不剔除，交給後續流程判斷
    return price * lot_size <= equity * max_position_pct


def holding_needs_review(pnl_pct: float | None, signals: list[str], stop_loss_pct: float,
                         take_profit_pct: float, hours_since: float | None, review_hours: float) -> str | None:
    """持股是否需要重新分析；需要時回傳原因，不需要回傳 None。

    - 虧損達停損的一半、或獲利達停利的一半（接近出場點）
    - 出現轉弱訊號（BEAR_SIGNALS）
    - 太久沒有分析（或從未分析）
    """
    if pnl_pct is not None and pnl_pct <= -stop_loss_pct / 2:
        return f"虧損 {pnl_pct:.2f}%，接近停損 -{stop_loss_pct:g}%"
    if pnl_pct is not None and pnl_pct >= take_profit_pct / 2:
        return f"獲利 {pnl_pct:.2f}%，接近停利 +{take_profit_pct:g}%"
    weak = [s for s in signals if s in BEAR_SIGNALS]
    if weak:
        return "出現轉弱訊號：" + "、".join(weak)
    if hours_since is None or hours_since >= review_hours:
        return "例行檢查"
    return None


def sort_candidates(rows: list[dict]) -> list[dict]:
    """持股優先；其次未過熱的優先；再依技術分數高低。"""
    return sorted(rows, key=lambda r: (0 if r.get("holding") else 1, 1 if r.get("overheated") else 0,
                                       -(r.get("score") or -99)))
