"""Azure OpenAI 整合測試（真的呼叫模型，會產生費用；執行：pytest -m azure -s）。

斷言的是「規則與格式」而不是模型的看法：結論格式能被 Python 解析、該呼叫的工具有呼叫、
風控會否決超限的單、成交價等於回放日收盤價等。
"""

from __future__ import annotations

from agent_framework import Agent

from agents import news_sentiment, risk_manager, technical_analyst
from agents.orchestrator import ChatOrchestrator, TradeDecision, build_decision_prompt, create_decision_agent
from agents.workflow import AgentSet, TradingWorkflow
from tests.integration.conftest import REPLAY_DATE

SYMBOL, NAME = "2412", "中華電"


def _tool_names(response) -> list[str]:
    return [c.name for m in response.messages for c in m.contents if c.type == "function_call"]


async def test_technical_agent_uses_mcp_and_gives_parsable_verdict(replay_env):
    from agents.mcp_tools import twstock_data_tool

    tool = twstock_data_tool(["get_indicators", "get_quote", "get_kline", "market_status"])
    try:
        agent = technical_analyst.create_technical_agent(tools=[tool])
        r = await agent.run(technical_analyst.build_prompt(SYMBOL))
    finally:
        await tool.close()
    assert "get_indicators" in _tool_names(r)                   # 數字來自 MCP（Python 計算）
    v = technical_analyst.parse_verdict(r.text)
    assert v.verdict in ("偏多", "偏空", "中性") and v.confidence in ("高", "中", "低")
    assert REPLAY_DATE in r.text                                  # 知道自己在看回放日的資料
    assert "推估" not in r.text                                   # 回放日收盤價是實際價格，不是推估值


async def test_news_agent_respects_search_limit_and_format(replay_env):
    agent = news_sentiment.create_news_agent(as_of=replay_env.current_date(), max_searches=2)
    r = await agent.run(news_sentiment.build_prompt(SYMBOL, NAME, as_of=replay_env.current_date()))
    searches = [c for m in r.messages for c in m.contents
                if c.type == "search_tool_call" and getattr(getattr(c, "raw_representation", None), "action", None)
                and getattr(c.raw_representation.action, "type", "") == "search"]
    assert 1 <= len(searches) <= 2                                # API 強制的搜尋次數上限
    v = news_sentiment.parse_news_verdict(r.text)
    assert v.verdict in ("正面", "負面", "中性", "無法判斷")


async def test_decision_agent_structured_output_follows_baseline_rule():
    """未持有時技術面無法判斷 → 依規則不能買、也不能賣。"""
    agent = create_decision_agent()
    prompt = build_decision_prompt(SYMBOL, NAME, None, "技術面結論：無法判斷（資料不足）", "新聞面結論：中性")
    r = await agent.run(prompt, options={"response_format": TradeDecision})
    d = r.value
    assert isinstance(d, TradeDecision)
    assert d.action == "hold" and d.rationale


async def test_risk_agent_vetoes_order_over_limits(account):
    """單筆遠超過資金與部位上限：風控一定要否決，且不能發出核准單號。"""
    agents = AgentSet()
    try:
        r = await agents.risk().run(risk_manager.build_prompt(
            SYMBOL, "buy", 500_000, "技術面結論：偏多（信心：高）", "新聞面結論：正面（信心：高）"))
    finally:
        await agents.close()
    d = risk_manager.parse_risk_decision(r.text)
    assert not d.approved and d.approval_id is None


async def test_full_workflow_in_replay(account, replay_env):
    """完整流程：無論決策為何，都要符合規則；若成交，價格必須是回放日收盤價。"""
    events = []

    async def emit(stage, who, data):
        events.append(stage)

    async def confirm(proposal) -> bool:
        return True

    report = await TradingWorkflow(account, AgentSet(), require_confirmation=True).run(
        SYMBOL, emit=emit, confirm=confirm)
    assert report.outcome in ("hold", "vetoed", "filled", "not_executed")
    assert report.technical_verdict != "無法判斷" and report.decision is not None
    assert report.total_tokens() > 0 and "done" in events
    acct = account.store.load()
    if report.outcome == "filled":
        import pandas as pd

        close = float(replay_env.bars(SYMBOL).loc[pd.Timestamp(replay_env.current_date()), "close"])
        order = acct["orders"][-1]
        assert order["status"] == "filled"
        assert order["reasons"]["technical"] and order["reasons"]["risk_approval_id"]   # 每筆交易都有理由
        assert order["fill"]["price_source"] == "replay_close"
        assert abs(order["fill"]["price"] - close) < 1e-6
    else:
        assert acct["positions"] == {}
    print(f"\n[完整流程] {report.outcome_label}，{report.total_tokens():,} tokens，約 ${report.cost_usd():.4f}")


async def test_chat_orchestrator_multi_turn(account):
    """多輪對話：第二輪要能引用第一輪的結果。"""
    wf = TradingWorkflow(account, AgentSet(), require_confirmation=True)
    # 不需要技術／新聞子 Agent：放兩個不會被用到的輕量 Agent，避免啟動 MCP
    from agents.llm import create_chat_client

    client = create_chat_client("worker")
    dummy = Agent(client=client, name="unused", instructions="不會被呼叫")
    chat = ChatOrchestrator(wf, technical_agent=dummy, news_agent=dummy)
    try:
        r1 = await chat.run("我的模擬帳戶現在有多少現金？")
        assert "get_account_overview" in _tool_names(r1)
        r2 = await chat.run("剛剛的現金換算成「萬元」是多少？只回答數字與單位。")
        assert "100" in r2.text and "萬" in r2.text
    finally:
        await chat.close()
