<!--
來源：SKE-Labs/agent-trading-skills（Apache-2.0）skills/technical-strategies/moving-average-crossover/SKILL.md
     https://github.com/SKE-Labs/agent-trading-skills ，commit b14565f
修改（本專案）：刪除 Workflow（呼叫本系統沒有的工具與畫圖）、需自行計算的步驟、
     Evidence and Validation（回測校準流程）；保留訊號定義與 Key Rules，並加上「本系統對應欄位」一節。
授權全文：skills/third_party/LICENSE-SKE-Labs-Apache-2.0.txt
-->
# Moving Average Crossover

MA crossovers provide systematic signals for trend identification and entry timing.

## Signals

- **Golden Cross (bullish)**: fast MA crosses above slow MA. Record price versus both averages as a candidate filter.
- **Death Cross (bearish)**: fast MA crosses below slow MA. Record price versus both averages as a candidate filter.
- Basic crossover is simple but prone to whipsaws in ranges.
- All MAs aligned = ordered-average state; not independent confirmation.
- MA as dynamic S/R: in an uptrend the MA acts as support; in a downtrend it acts as resistance.

## Key Rules

- Faster averages react sooner and trade more often; reliability is empirical after costs.
- EMA weights recent data more heavily; SMA weights its window equally.
- MA crossovers only work in trending regimes.

## 本系統對應欄位（get_indicators）

- `ma.ma5`、`ma.ma20`、`ma.ma60`（SMA）與 `close`
- `signals.ma5_cross_up_ma20` / `signals.ma5_cross_down_ma20`、`signals.ma5_above_ma20`、`signals.close_above_ma20`：程式已判斷好的交叉
- 不要自行比較多日資料推算交叉，只引用 signals
