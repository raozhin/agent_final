# 第三方內容說明

以下檔案改寫自 [SKE-Labs/agent-trading-skills](https://github.com/SKE-Labs/agent-trading-skills)
（commit b14565f，Apache License 2.0，授權全文見 `LICENSE-SKE-Labs-Apache-2.0.txt`）：

| 本專案檔案 | 原始檔案 |
|---|---|
| skills/technical-analysis/references/moving-average-crossover.md | skills/technical-strategies/moving-average-crossover/SKILL.md |
| skills/technical-analysis/references/rsi.md | skills/technical-strategies/rsi-divergence/SKILL.md |
| skills/technical-analysis/references/stochastic-kd.md | skills/technical-strategies/stochastic-trading/SKILL.md |
| skills/technical-analysis/references/macd.md | skills/technical-strategies/macd-trading/SKILL.md |
| skills/technical-analysis/references/bollinger-bands.md | skills/technical-strategies/bollinger-bands/SKILL.md |
| skills/news-evaluation/references/sentiment-analysis.md | skills/fundamental-analysis/sentiment-analysis/SKILL.md |

共同修改：
- 刪除 Workflow：原文呼叫本系統沒有的工具（get_indicators(indicator_code=…)、get_candles_around_date、
  draw_chart_analysis、get_financial_news），保留會讓 Agent 呼叫不存在的工具。
- 刪除需要 LLM 自行計算的步驟（例如布林通道寬度公式），符合本專案「數字一律由 Python 計算」的規則。
- 刪除 Evidence and Validation、Numeric Models 等回測校準流程（本專案不做策略回測）。
- 新增「本系統對應欄位」一節，對應 tools/indicators.py 的輸出欄位。
- 每個檔案開頭註明來源與修改內容。

其餘技能（各 SKILL.md 入口、trading-strategy）為本專案自行撰寫。
