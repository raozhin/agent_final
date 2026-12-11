"""Agent Skills：從 skills/ 資料夾載入技能（課堂範例 SkillsProvider.from_paths 寫法）。

SkillsProvider 採「漸進揭露」：
1. 系統提示詞只放技能名稱與描述（每個約 100 token）
2. Agent 需要時呼叫 load_skill 讀取 SKILL.md 全文
3. 需要細節時再呼叫 read_skill_resource 讀 references/ 底下的檔案

每個 Agent 只掛自己需要的技能，避免不相關的技能描述佔用 token。
本專案的技能都是純文字（沒有腳本），因此關閉腳本副檔名；
load_skill／read_skill_resource 只讀本機受信任的檔案，免逐次核准，
run_skill_script 維持需要核准（且沒有腳本可跑）。
"""

from __future__ import annotations

from agent_framework import SkillsProvider

from config import SKILLS_DIR

TECHNICAL = "technical-analysis"
NEWS = "news-evaluation"
STRATEGY = "trading-strategy"
ALL_SKILLS = (TECHNICAL, NEWS, STRATEGY)


def skills_provider(*names: str) -> SkillsProvider:
    """建立只包含指定技能的 SkillsProvider。"""
    if not names:
        raise ValueError("至少要指定一個技能")
    unknown = [n for n in names if n not in ALL_SKILLS]
    if unknown:
        raise ValueError(f"未知的技能：{unknown}")
    return SkillsProvider.from_paths(
        [SKILLS_DIR / n for n in names],
        script_extensions=(),                    # 不載入任何腳本
        disable_load_skill_approval=True,
        disable_read_skill_resource_approval=True,
    )


def load_instruction(name: str) -> str:
    """給 Agent 指示用的一句話：要求先載入指定技能。"""
    return f"\n\n## 技能\n開始分析前，先呼叫 load_skill 載入「{name}」技能，依照其中的方法判斷；需要細節時再用 read_skill_resource 讀參考檔。"
