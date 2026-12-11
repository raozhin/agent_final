<!--
來源：SKE-Labs/agent-trading-skills（Apache-2.0）skills/fundamental-analysis/sentiment-analysis/SKILL.md
     https://github.com/SKE-Labs/agent-trading-skills ，commit b14565f
修改（本專案）：刪除 Workflow（呼叫本系統沒有的新聞工具）、Numeric Models、
     Calculate Composite、Cycle Phase 與 Evidence and Validation（回測校準流程）；保留證據欄位、標籤與 Key Rules。
授權全文：skills/third_party/LICENSE-SKE-Labs-Apache-2.0.txt
-->
# Sentiment Analysis

Build a source-dated evidence set. Sentiment may describe language or positioning; it does not become a return forecast without calibration.

## Evidence Fields

| Field | Requirement |
|---|---|
| Source | Publisher, URL, publication and event time |
| Provenance | Primary filing/release, original reporting, analysis, or social claim |
| Content | Verifiable facts, management view, and analyst interpretation separated |
| Novelty | New information, update/revision, or duplicate/syndicated item |
| Scope | Entity, event, horizon, and affected metric |

## Labeling

| Label | Meaning |
|---|---|
| Positive / negative / mixed / neutral | Direction of language toward the named metric and horizon |
| Fact / interpretation / claim | Epistemic type; unverified claims cannot outweigh primary evidence |
| New / revision / duplicate | Information novelty and deduplication status |

## Key Rules

- Never invent a composite from subjective weights; use transparent labels.
- Prioritize primary evidence for facts and explicitly flag unverified claims.
- NEVER only seek confirming news — always search both bullish and bearish angles.
- When high-credibility sources disagree, reduce conviction rather than picking a side.
- Agreement among syndicated or correlated sources does not create independent confidence.
- Extreme language can persist and sources are correlated; return "no sentiment edge" when evidence is sparse or stale.
