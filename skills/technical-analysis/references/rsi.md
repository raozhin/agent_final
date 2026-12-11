<!--
來源：SKE-Labs/agent-trading-skills（Apache-2.0）skills/technical-strategies/rsi-divergence/SKILL.md
     https://github.com/SKE-Labs/agent-trading-skills ，commit b14565f
修改（本專案）：刪除 Workflow（呼叫本系統沒有的工具與畫圖）、需自行計算的步驟、
     Evidence and Validation（回測校準流程）；保留訊號定義與 Key Rules，並加上「本系統對應欄位」一節。
授權全文：skills/third_party/LICENSE-SKE-Labs-Apache-2.0.txt
-->
# RSI and RSI Divergence

RSI divergence is a geometric relationship between confirmed price pivots and RSI values at the same timestamps. It is a candidate feature, not a reversal signal by itself.

## Divergence Types

| Type | Price Action | RSI Action | Signal |
|---|---|---|---|
| Regular bullish | Lower Low | Higher Low | Candidate bullish regular divergence |
| Regular bearish | Higher High | Lower High | Candidate bearish regular divergence |
| Hidden bullish | Higher Low | Lower Low | Trend continues up |
| Hidden bearish | Lower High | Higher High | Trend continues down |

## RSI Zones

| Level | Interpretation |
|---|---|
| High band (conventional 70) | Context for bearish candidates |
| Low band (conventional 30) | Context for bullish candidates |
| Mid-range | Descriptive only |

## Key Rules

- Divergence alone is `watch`, not an entry.
- Do not convert correlated price/structure features into a high-probability claim without calibration.

## 本系統對應欄位（get_indicators）

- `rsi14`（Wilder 平滑）；`signals.rsi_overbought` / `signals.rsi_oversold`
- 本系統**沒有**提供價格轉折點（pivot）偵測，因此不要宣稱出現背離；只用 RSI 區間描述動能
