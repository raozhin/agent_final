<!--
來源：SKE-Labs/agent-trading-skills（Apache-2.0）skills/technical-strategies/stochastic-trading/SKILL.md
     https://github.com/SKE-Labs/agent-trading-skills ，commit b14565f
修改（本專案）：刪除 Workflow（呼叫本系統沒有的工具與畫圖）、需自行計算的步驟、
     Evidence and Validation（回測校準流程）；保留訊號定義與 Key Rules，並加上「本系統對應欄位」一節。
授權全文：skills/third_party/LICENSE-SKE-Labs-Apache-2.0.txt
-->
# Stochastic (KD)

Stochastic measures momentum by comparing closing price to the price range over a period.

| Line | Description | Use |
|---|---|---|
| %K | Main line (fast) | Primary signal |
| %D | Signal line | Confirmation |

## Signals

- **Overbought/oversold**: 20/80 are conventional seeds; a cross creates a candidate trigger, not an automatic trade.
- **%K/%D crossover**: %K crosses above %D → bullish feature; %K crosses below %D → bearish.
- **Momentum**: %K above 50 and rising → bullish momentum; %K below 50 and falling → bearish momentum.
- **Trending markets**: persistent extremes are possible.

## Key Rules

- Never trade from an extreme label alone.
- Treat the standard parameters as a conventional baseline.

## 本系統對應欄位（get_indicators）

- `kd.k`、`kd.d`：台股慣用 9 日 KD（K、D 以 2/3、1/3 平滑，非原文的 14/3/3）
- `signals.kd_golden_cross` / `signals.kd_death_cross`：程式已判斷好的交叉；`signals.kd_overbought` / `signals.kd_oversold`
