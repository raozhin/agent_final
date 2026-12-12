"""試跑成績統計（純 Python 計算；報告上的數字都由這裡算，不讓 LLM 計算）。

- 權益曲線：自動模式每天收盤後記錄一筆總資產（data/autopilot/equity.jsonl）
- 報酬率、最大回撤（從高點回落的最大幅度）
- 已平倉交易的勝率、平均獲利／虧損
- 同期大盤對照：0050 的報酬率
"""

from __future__ import annotations


def pct(a: float, b: float) -> float | None:
    """由 a 變到 b 的報酬率（%）。"""
    return round((b - a) / a * 100, 2) if a else None


def max_drawdown(equities: list[float]) -> dict:
    """最大回撤：權益從前高回落的最大百分比（回傳負值或 0）。"""
    peak, worst, peak_i, trough_i, best_peak_i = None, 0.0, 0, 0, 0
    for i, v in enumerate(equities):
        if peak is None or v > peak:
            peak, peak_i = v, i
        dd = (v - peak) / peak * 100 if peak else 0.0
        if dd < worst:
            worst, trough_i, best_peak_i = dd, i, peak_i
    return {"max_drawdown_pct": round(worst, 2), "peak_index": best_peak_i, "trough_index": trough_i}


def trade_stats(orders: list[dict]) -> dict:
    """成交統計；勝率只算已平倉（賣出）的交易，依每筆賣出的已實現損益判斷。"""
    filled = [o for o in orders if o.get("status") == "filled"]
    sells = [o for o in filled if o["side"] == "sell" and (o.get("fill") or {}).get("realized_pnl") is not None]
    pnls = [o["fill"]["realized_pnl"] for o in sells]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    return {
        "filled": len(filled),
        "buys": sum(1 for o in filled if o["side"] == "buy"),
        "sells": len(sells),
        "rejected": sum(1 for o in orders if o.get("status") == "rejected"),
        "win_rate_pct": round(len(wins) / len(pnls) * 100, 1) if pnls else None,
        "avg_win": round(sum(wins) / len(wins), 2) if wins else None,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else None,
        "realized_pnl": round(sum(pnls), 2),
        "symbols_traded": sorted({o["symbol"] for o in filled}),
    }


def outcome_counts(log_entries: list[dict]) -> dict[str, int]:
    """自動模式各輪分析結果的次數（觀望、風控否決、成交…）。"""
    counts: dict[str, int] = {}
    for e in log_entries:
        for a in [*e.get("analyses", []), *e.get("exits", [])]:
            label = a.get("outcome_label") or a.get("outcome")
            counts[label] = counts.get(label, 0) + 1
    return counts


def summarize(account: dict, equity_curve: list[dict], orders: list[dict], log_entries: list[dict],
              benchmark: dict | None = None) -> dict:
    """整合成一份成績摘要（dict）。benchmark：{"symbol", "start_close", "end_close"}。"""
    curve = [p["equity"] for p in equity_curve]
    dd = max_drawdown(curve) if curve else {"max_drawdown_pct": None}
    bench_ret = pct(benchmark["start_close"], benchmark["end_close"]) \
        if benchmark and benchmark.get("start_close") and benchmark.get("end_close") else None
    total = account.get("total_return_pct")
    return {
        "start_date": equity_curve[0]["date"] if equity_curve else None,
        "end_date": equity_curve[-1]["date"] if equity_curve else None,
        "days": len(equity_curve),
        "initial_cash": account.get("initial_cash"),
        "equity": account.get("equity"),
        "total_return_pct": total,
        "max_drawdown_pct": dd["max_drawdown_pct"],
        "benchmark_symbol": benchmark.get("symbol") if benchmark else None,
        "benchmark_return_pct": bench_ret,
        "excess_return_pct": round(total - bench_ret, 2) if total is not None and bench_ret is not None else None,
        "trades": trade_stats(orders),
        "outcomes": outcome_counts(log_entries),
        "rounds": len(log_entries),
        "cost_usd": round(sum(e.get("cost_usd", 0) for e in log_entries), 4),
        "positions": [{"symbol": p["symbol"], "name": p.get("name"), "shares": p["shares"],
                       "pnl_pct": p.get("net_pct")} for p in account.get("positions", [])],
    }


def summary_md(s: dict, mode: str) -> str:
    """成績摘要的 Markdown（給介面、報告用）。"""
    def fmt(v, suffix="%"):
        return "—" if v is None else f"{v:+.2f}{suffix}"

    t = s["trades"]
    lines = [
        f"## 試跑成績（{'回放' if mode == 'replay' else '即時'}，{s['start_date'] or '—'} ～ {s['end_date'] or '—'}，"
        f"共 {s['days']} 個交易日）",
        "",
        "| 項目 | 數值 |",
        "|---|---:|",
        f"| 總報酬率 | {fmt(s['total_return_pct'])} |",
        f"| 同期 {s['benchmark_symbol'] or '0050'} 報酬率 | {fmt(s['benchmark_return_pct'])} |",
        f"| 超額報酬 | {fmt(s['excess_return_pct'])} |",
        f"| 最大回撤 | {fmt(s['max_drawdown_pct'])} |",
        f"| 成交筆數（買／賣） | {t['filled']}（{t['buys']}／{t['sells']}） |",
        f"| 已平倉勝率 | {'—' if t['win_rate_pct'] is None else str(t['win_rate_pct']) + '%'} |",
        f"| 已實現損益 | {t['realized_pnl']:+,.0f} 元 |",
        f"| 自動模式輪數／估算花費 | {s['rounds']} 輪／${s['cost_usd']:.2f} |",
    ]
    if s["outcomes"]:
        lines += ["", "**各次分析結果**：" + "、".join(f"{k} {v} 次" for k, v in s["outcomes"].items())]
    if s["positions"]:
        lines += ["", "**目前持股**：" + "、".join(
            f"{p['symbol']} {p['name'] or ''}（{fmt(p['pnl_pct'])}）" for p in s["positions"])]
    if t["symbols_traded"]:
        lines += ["", "**交易過的股票**：" + "、".join(t["symbols_traded"])]
    lines += ["", "註：樣本期間短，成績受運氣影響大，僅供參考；全部為模擬交易。"]
    return "\n".join(lines)
