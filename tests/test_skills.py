"""Agent Skills 的測試：檔案結構、欄位對應、授權標示，以及 Agent 實際載入技能（假 LLM）。"""

import re

import numpy as np
import pandas as pd
import pytest
from agent_framework import Agent

from agents import news_sentiment, risk_manager, technical_analyst, trade_executor
from agents.orchestrator import create_decision_agent
from agents.skills import ALL_SKILLS, NEWS, STRATEGY, TECHNICAL, skills_provider
from config import SKILLS_DIR
from tests.fakes import ScriptedChatClient, reply, tool_call
from tools.indicators import indicator_snapshot

THIRD_PARTY_FILES = [
    "technical-analysis/references/moving-average-crossover.md",
    "technical-analysis/references/rsi.md",
    "technical-analysis/references/stochastic-kd.md",
    "technical-analysis/references/macd.md",
    "technical-analysis/references/bollinger-bands.md",
    "news-evaluation/references/sentiment-analysis.md",
]


def all_skill_texts():
    return {p.relative_to(SKILLS_DIR).as_posix(): p.read_text(encoding="utf-8")
            for p in SKILLS_DIR.rglob("*.md")}


# ---------------------------------------------------------------------------
# 檔案結構
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_SKILLS)
def test_skill_frontmatter(name):
    text = (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", text)
    assert m, "SKILL.md 開頭要有 name 與 description"
    assert m.group(1) == name
    assert len(m.group(2)) > 20


@pytest.mark.parametrize("name", ALL_SKILLS)
def test_referenced_resources_exist(name):
    text = (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    for ref in re.findall(r"`(references/[\w.-]+\.md)`", text):
        assert (SKILLS_DIR / name / ref).is_file(), f"{name} 引用的 {ref} 不存在"


def test_signal_field_names_match_indicator_output():
    n = 120
    idx = pd.date_range("2026-01-01", periods=n)
    close = pd.Series(np.linspace(100, 120, n) + np.sin(np.arange(n)), index=idx)
    df = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1000}, index=idx)
    snap = indicator_snapshot(df)
    text = "\n".join(all_skill_texts().values())
    for sig in set(re.findall(r"signals\.(\w+)", text)):
        assert sig in snap["signals"], f"技能提到不存在的訊號 {sig}"
    for group, key in set(re.findall(r"`(ma|kd|macd|bollinger)\.(\w+)`", text)):
        assert key in snap[group], f"技能提到不存在的欄位 {group}.{key}"


def test_no_upstream_tools_or_scripts_left():
    """借用的技能原本會呼叫本系統沒有的工具，必須全部刪掉；也不能有可執行腳本。"""
    for path, text in all_skill_texts().items():
        if path.startswith("third_party/"):
            continue
        for bad in ("get_candles_around_date", "draw_chart_analysis", "get_financial_news", "indicator_code"):
            assert bad not in text, f"{path} 還留有 {bad}"
    assert not list(SKILLS_DIR.rglob("*.py")), "skills/ 底下不應該有腳本"


@pytest.mark.parametrize("rel", THIRD_PARTY_FILES)
def test_third_party_attribution(rel):
    text = (SKILLS_DIR / rel).read_text(encoding="utf-8")
    assert "SKE-Labs/agent-trading-skills" in text and "Apache-2.0" in text and "修改" in text
    notice = (SKILLS_DIR / "third_party" / "NOTICE.md").read_text(encoding="utf-8")
    assert f"skills/{rel}" in notice
    assert (SKILLS_DIR / "third_party" / "LICENSE-SKE-Labs-Apache-2.0.txt").is_file()


def test_skills_provider_rejects_unknown():
    with pytest.raises(ValueError):
        skills_provider("no-such-skill")
    with pytest.raises(ValueError):
        skills_provider()


# ---------------------------------------------------------------------------
# Agent 實際載入技能
# ---------------------------------------------------------------------------

class OptionsSpy(ScriptedChatClient):
    """記錄每次送給模型的 options（系統指示、工具清單）。"""

    def _inner_get_response(self, *, messages, stream, options, **kw):
        self.last_options = options
        return super()._inner_get_response(messages=messages, stream=stream, options=options, **kw)


def function_results(client):
    return [str(c.result) for m in client.requests[-1] for c in m.contents if c.type == "function_result"]


async def test_technical_agent_loads_skill_and_reference():
    client = OptionsSpy([
        tool_call("load_skill", skill_name=TECHNICAL),
        tool_call("read_skill_resource", skill_name=TECHNICAL, resource_name="references/macd.md"),
        reply("**技術面結論：中性**（信心：低）"),
    ])
    agent = technical_analyst.create_technical_agent(client=client, tools=[])
    result = await agent.run("2330")
    assert "中性" in result.text

    instructions = client.last_options["instructions"]
    assert "technical-analysis" in instructions and "load_skill" in instructions
    assert "trading-strategy" not in instructions          # 只掛自己需要的技能
    tool_names = {t.name for t in client.last_options["tools"]}
    assert {"load_skill", "read_skill_resource"} <= tool_names

    skill_body, macd_ref = function_results(client)
    assert "多空計分" in skill_body and "references/macd.md" in skill_body
    assert "macd.hist" in macd_ref and "SKE-Labs" in macd_ref


@pytest.mark.parametrize("factory, skill", [
    (lambda c: news_sentiment.create_news_agent(client=c, tools=[{"type": "web_search"}]), NEWS),
    (lambda c: risk_manager.create_risk_agent(client=c, tools=[]), STRATEGY),
    (lambda c: create_decision_agent(client=c), STRATEGY),
])
async def test_each_agent_advertises_its_skill(factory, skill):
    client = OptionsSpy([reply("ok")])
    await factory(client).run("hi")
    instructions = client.last_options["instructions"]
    assert skill in instructions
    for other in set(ALL_SKILLS) - {skill}:
        assert f"<name>{other}</name>" not in instructions


async def test_executor_has_no_skills():
    client = OptionsSpy([reply("**執行結果：未下單**")])
    await trade_executor.create_executor_agent(client=client, tools=[]).run("hi")
    assert "load_skill" not in {t.name for t in client.last_options.get("tools") or []}


async def test_news_agent_without_search_skips_skill():
    client = OptionsSpy([reply("**新聞面結論：無法判斷**")])
    await news_sentiment.create_news_agent(client=client, tools=[]).run("hi")
    assert "news-evaluation" not in client.last_options["instructions"]


async def test_skills_can_be_disabled():
    client = OptionsSpy([reply("ok")])
    await technical_analyst.create_technical_agent(client=client, tools=[], skills=False).run("hi")
    assert "load_skill" not in client.last_options["instructions"]


async def test_decision_agent_structured_output_after_loading_skill():
    """先載入技能、再輸出結構化決策（工具呼叫與 response_format 可並用）。"""
    from agents.orchestrator import TradeDecision

    client = OptionsSpy([
        tool_call("load_skill", skill_name=STRATEGY),
        reply('{"action": "hold", "confidence": "中", "rationale": "技術面中性，新聞面中性"}'),
    ])
    result = await create_decision_agent(client=client).run("決策", options={"response_format": TradeDecision})
    assert result.value.action == "hold"
    assert "決策矩陣" in function_results(client)[0]
