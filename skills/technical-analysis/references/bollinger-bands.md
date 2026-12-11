<!--
來源：SKE-Labs/agent-trading-skills（Apache-2.0）skills/technical-strategies/bollinger-bands/SKILL.md
     https://github.com/SKE-Labs/agent-trading-skills ，commit b14565f
修改（本專案）：刪除 Workflow（呼叫本系統沒有的工具與畫圖）、需自行計算的步驟、
     Evidence and Validation（回測校準流程）；保留訊號定義與 Key Rules，並加上「本系統對應欄位」一節。
授權全文：skills/third_party/LICENSE-SKE-Labs-Apache-2.0.txt
-->
# Bollinger Bands

Bollinger Bands measure volatility and identify potential reversals and breakouts.

| Band | Definition | Meaning |
|---|---|---|
| Middle | 20 SMA | Trend baseline |
| Upper | SMA + k StdDev | Upper volatility envelope |
| Lower | SMA − k StdDev | Lower volatility envelope |

## Signals

- **Mean reversion**: a band tag is descriptive, not a reversal signal.
- **Squeeze**: low relative volatility, not a sign that a breakout is imminent or directional.
- **Band riding**: in an uptrend price hugs the upper band; in a downtrend price hugs the lower band.

## Key Rules

- Never enter on a band tag alone.
- Per Bollinger's rules, an outside close is initially continuation information, not automatic reversal.
- Treat 20/2 as a conventional starting specification.

## 本系統對應欄位（get_indicators）

- `bollinger.upper`、`bollinger.mid`、`bollinger.lower`、`bollinger.percent_b`
- `percent_b` > 1：收在上軌外；< 0：收在下軌外；約 0.5：在中軌附近
- 不要自行計算通道寬度（原文的 Band Width 公式已刪除）
