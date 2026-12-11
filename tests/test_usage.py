"""用量紀錄與預算上限的測試（假 LLM，不呼叫 API）。"""

import csv

import pytest
from agent_framework import Agent, ChatResponse, Content, Message

from agents import usage
from agents.usage import BudgetExceededError, UsageLedger, UsageMiddleware, _count_web_search_calls
from agents.workflow import TradingWorkflow, WorkflowReport
from tests.fakes import ScriptedChatClient, reply, tool_call
from tests.test_workflow import FakeAgents, make_svc
from tools.cost import Prices, Usage, estimate_cost, usage_from_details
from ui import formatting as f

AZURE_DETAILS = {"input_token_count": 2414, "output_token_count": 937, "total_token_count": 3351,
                 "openai.reasoning_tokens": 512, "openai.cached_input_tokens": 1000}


# ---------------------------------------------------------------------------
# 花費估算
# ---------------------------------------------------------------------------

def test_usage_from_details():
    u = usage_from_details(AZURE_DETAILS, web_search_calls=2)
    assert (u.input_tokens, u.cached_input_tokens, u.output_tokens, u.reasoning_tokens, u.total_tokens) == \
           (2414, 1000, 937, 512, 3351)
    assert u.web_search_calls == 2
    assert usage_from_details(None) == Usage()
    # 其他欄位名稱（cache_read_input_token_count）也認得
    assert usage_from_details({"input_token_count": 10, "cache_read_input_token_count": 4}).cached_input_tokens == 4


def test_estimate_cost():
    p = Prices(input_per_1m=0.25, cached_input_per_1m=0.025, output_per_1m=2.0, web_search_per_1k=10.0)
    # 1,414 一般輸入 + 1,000 快取輸入 + 937 輸出
    expected = (1414 * 0.25 + 1000 * 0.025 + 937 * 2.0) / 1e6
    assert estimate_cost(usage_from_details(AZURE_DETAILS), p) == round(expected, 6)
    assert estimate_cost(Usage(web_search_calls=3), p) == 0.03


# ---------------------------------------------------------------------------
# 紀錄檔
# ---------------------------------------------------------------------------

def test_ledger_records_and_totals(tmp_path):
    ledger = UsageLedger(tmp_path / "usage_log.csv", budget_limit_usd=1.0, prices=Prices())
    ledger.record("TechnicalAnalyst", "gpt-5-mini", Usage(input_tokens=1_000_000))
    ledger.record("NewsSentimentAnalyst", "gpt-5-mini", Usage(output_tokens=100_000, web_search_calls=1))
    rows = list(csv.DictReader((tmp_path / "usage_log.csv").open(encoding="utf-8")))
    assert len(rows) == 2 and rows[0]["agent"] == "TechnicalAnalyst"      # 只有一行標題
    assert ledger.total_cost() == pytest.approx(0.25 + 0.2 + 0.01)
    s = ledger.summary()
    assert s["calls"] == 2 and s["by_agent"]["NewsSentimentAnalyst"]["cost_usd"] == pytest.approx(0.21)
    assert not s["exceeded"] and s["used_pct"] == pytest.approx(46.0)

    ledger.record("RiskManager", "gpt-5-mini", Usage(input_tokens=3_000_000))   # 總額變動後快取要失效
    assert ledger.total_cost() == pytest.approx(1.21) and ledger.exceeded()


def test_ollama_is_free_and_never_blocked(tmp_path):
    ledger = UsageLedger(tmp_path / "u.csv", budget_limit_usd=0.0, prices=Prices(), provider="ollama")
    rec = ledger.record("TechnicalAnalyst", "qwen2.5:7b", Usage(input_tokens=10_000_000))
    assert rec.cost_usd == 0.0 and not ledger.exceeded()


def test_count_web_search_calls():
    msg = Message("assistant", [
        Content.from_search_tool_call(call_id="ws_1", tool_name="web_search", arguments={}),
        Content.from_search_tool_call(call_id="ws_2", tool_name="web_search", arguments={}),
        Content.from_search_tool_call(call_id="fs_1", tool_name="file_search", arguments={}),
        Content.from_text("ok"),
    ])
    assert _count_web_search_calls(ChatResponse(messages=[msg])) == 2


# ---------------------------------------------------------------------------
# Middleware：每次呼叫模型都記錄、預算用完就不呼叫
# ---------------------------------------------------------------------------

async def echo() -> str:
    """測試工具"""
    return "x"


async def test_middleware_records_every_model_call(isolated_usage_ledger):
    client = ScriptedChatClient([tool_call("echo"), reply("完成")])
    agent = Agent(client=client, name="a", tools=[echo], middleware=[UsageMiddleware("TechnicalAnalyst")])
    await agent.run("hi")
    rows = isolated_usage_ledger.records()
    assert [r["agent"] for r in rows] == ["TechnicalAnalyst", "TechnicalAnalyst"]   # 工具迴圈兩輪都記到
    assert [int(r["total_tokens"]) for r in rows] == [120, 250]


async def test_middleware_records_streaming(isolated_usage_ledger):
    agent = Agent(client=ScriptedChatClient([reply("串流")]), name="a", middleware=[UsageMiddleware("Chat")])
    stream = agent.run("hi", stream=True)
    async for _ in stream:
        pass
    await stream.get_final_response()
    rows = isolated_usage_ledger.records()
    assert len(rows) == 1 and rows[0]["agent"] == "Chat" and rows[0]["total_tokens"] == "250"


async def test_budget_exceeded_blocks_before_calling_model(tmp_path):
    ledger = UsageLedger(tmp_path / "u.csv", budget_limit_usd=0.001, prices=Prices())
    ledger.record("x", "m", Usage(input_tokens=1_000_000))    # $0.25 > 上限
    client = ScriptedChatClient([reply("不該被呼叫")])
    agent = Agent(client=client, name="a", middleware=[UsageMiddleware("a", ledger)])
    with pytest.raises(BudgetExceededError, match="預算已用完"):
        await agent.run("hi")
    assert client.requests == []          # 完全沒有呼叫模型


async def test_factories_attach_usage_middleware(isolated_usage_ledger):
    from agents import risk_manager, technical_analyst, trade_executor

    for factory, name in [(technical_analyst.create_technical_agent, technical_analyst.NAME),
                          (risk_manager.create_risk_agent, risk_manager.NAME),
                          (trade_executor.create_executor_agent, trade_executor.NAME)]:
        await factory(client=ScriptedChatClient([reply("ok")]), tools=[]).run("hi")
    assert [r["agent"] for r in isolated_usage_ledger.records()] == \
           [technical_analyst.NAME, risk_manager.NAME, trade_executor.NAME]


# ---------------------------------------------------------------------------
# 交易流程的預算關卡
# ---------------------------------------------------------------------------

async def test_workflow_skips_everything_when_budget_exhausted(tmp_path):
    ledger = UsageLedger(tmp_path / "u.csv", budget_limit_usd=0.01, prices=Prices())
    ledger.record("x", "m", Usage(input_tokens=1_000_000))
    usage.set_ledger(ledger)
    svc = make_svc(tmp_path)
    agents = FakeAgents(svc)
    report = await TradingWorkflow(svc, agents, require_confirmation=False).run("2884")
    assert report.outcome == "budget" and agents.created == []
    assert "預算已用完" in report.guardrail_notes[0]


async def test_workflow_budget_runs_out_midway_never_orders(tmp_path):
    """第一次模型呼叫後就超過上限：之後的 Agent 全部被擋，結果保守、不會下單。"""
    ledger = UsageLedger(tmp_path / "u.csv", budget_limit_usd=0.00001, prices=Prices())
    usage.set_ledger(ledger)
    svc = make_svc(tmp_path)

    class MeteredAgents(FakeAgents):
        def _wrap(self, agent, name):
            agent.middleware = [UsageMiddleware(name, ledger)]
            return agent

        def technical(self):
            return self._wrap(super().technical(), "TechnicalAnalyst")

        def news(self, as_of=None):
            return self._wrap(super().news(as_of), "NewsSentimentAnalyst")

        def decision(self):
            return self._wrap(super().decision(), "Orchestrator")

    report = await TradingWorkflow(svc, MeteredAgents(svc), require_confirmation=False).run("2884")
    assert report.outcome in ("hold", "vetoed", "not_executed")
    assert svc.store.load()["positions"] == {}
    assert any("預算已用完" in n for n in report.guardrail_notes)


# ---------------------------------------------------------------------------
# 介面格式
# ---------------------------------------------------------------------------

def test_budget_formatting(tmp_path):
    ledger = UsageLedger(tmp_path / "u.csv", budget_limit_usd=1.0, prices=Prices())
    ledger.record("TechnicalAnalyst", "m", Usage(input_tokens=3_400_000))     # $0.85
    s = ledger.summary()
    assert f.budget_md(s).startswith("🟠") and "$0.85 / $1.00" in f.budget_md(s)
    assert "已超過預算 80%" in f.cost_footer(0.0123, s) and "$0.0123" in f.cost_footer(0.0123, s)
    detail = f.usage_detail_md(s)
    assert "| TechnicalAnalyst | 1 | 3,400,000 | $0.8500 |" in detail


def test_report_cost():
    r = WorkflowReport(symbol="2884", usage={"a": {"input_token_count": 1_000_000, "output_token_count": 0}})
    assert r.cost_usd() == pytest.approx(0.25)
    assert "$0.2500" in r.summary_markdown()


async def test_news_agent_enforces_search_limit():
    """搜尋次數由 API 參數 max_tool_calls 強制；沒有搜尋工具時不送這個參數。"""
    from agents import news_sentiment

    class Spy(ScriptedChatClient):
        def _inner_get_response(self, *, messages, stream, options, **kw):
            self.options = options
            return super()._inner_get_response(messages=messages, stream=stream, options=options, **kw)

    client = Spy([reply("**新聞面結論：中性**")])
    await news_sentiment.create_news_agent(client=client, tools=[{"type": "web_search"}], skills=False,
                                           max_searches=2).run("hi")
    assert client.options["max_tool_calls"] == 2

    client = Spy([reply("**新聞面結論：無法判斷**")])
    await news_sentiment.create_news_agent(client=client, tools=[], skills=False).run("hi")
    assert "max_tool_calls" not in client.options
