<!--
來源：SKE-Labs/agent-trading-skills（Apache-2.0）skills/technical-strategies/macd-trading/SKILL.md
     https://github.com/SKE-Labs/agent-trading-skills ，commit b14565f
修改（本專案）：刪除 Workflow（呼叫本系統沒有的工具與畫圖）、需自行計算的步驟、
     Evidence and Validation（回測校準流程）；保留訊號定義與 Key Rules，並加上「本系統對應欄位」一節。
授權全文：skills/third_party/LICENSE-SKE-Labs-Apache-2.0.txt
-->
# MACD

MACD combines trend-following and momentum analysis.

| Component | Definition | Use |
|---|---|---|
| MACD line (DIF) | 12 EMA − 26 EMA | Trend direction |
| Signal line | 9 EMA of MACD | Entry trigger |
| Histogram | MACD − Signal | Momentum strength |
| Zero line | Centerline | Bull/bear boundary |

## Signals

- **Crossover**: MACD crosses above signal → bullish; below → bearish. Whether a cross occurs above or below zero is context; do not assign strength without validation.
- **Zero line**: MACD above zero = bullish trend; below zero = bearish trend.
- **Histogram**: growing = increasing momentum; shrinking = weakening momentum (often precedes crossover).

## Key Rules

- A crossover is a lagged price-derived feature, not an edge by itself.
- Treat 12/26/9 as the conventional baseline.

## 本系統對應欄位（get_indicators）

- `macd.dif`、`macd.signal`、`macd.hist`（12/26/9）
- `signals.macd_cross_up` / `signals.macd_cross_down`
- 快照只有最新一日，無法判斷柱狀體「放大或縮小」時就不要描述趨勢變化
