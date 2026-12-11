"""新聞情緒、風控、交易執行 Agent 的單元測試（假 LLM，不呼叫 API）。

風控→交易執行的串接測試使用「真的」模擬帳戶邏輯（暫存資料夾），
驗證否決權確實由程式強制執行：沒有程式發出的核准單號就無法成交。
"""

import pytest

from agents import news_sentiment as news
from agents import risk_manager as risk
from agents import trade_executor as ex
from config import Settings
from mcp_servers.paper_account import account as acc
from mcp_servers.paper_account.server import PaperAccountService
from mcp_servers.paper_account.store import AccountStore
from tests.fakes import ScriptedChatClient, reply, tool_call
from tests.test_paper_account import FakePrices, Clock

APPROVAL = "RA-20261214100000-a1b2c3"


# ---------------------------------------------------------------------------
# 新聞情緒
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,verdict,conf,major", [
    ("**新聞面結論：負面**（信心：高）\n- 重大利空：有（遭主管機關裁罰）", "負面", "高", True),
    ("- 重大利空：無\n新聞面結論：正面（信心：中）", "正面", "中", False),
    ("新聞面結論：無重大消息", "無重大消息", None, False),
    ("搜尋失敗", "無法判斷", None, False),
])
def test_parse_news_verdict(text, verdict, conf, major):
    v = news.parse_news_verdict(text)
    assert (v.verdict, v.confidence, v.major_risk) == (verdict, conf, major)


def test_web_search_tool_for_azure_client():
    from agents.llm import create_chat_client

    s = Settings(model_provider="azure", azure_endpoint="https://x/openai/v1", azure_api_key="k",
                 azure_deployment="gpt-5-mini")
    tool = news.web_search_tool(create_chat_client("worker", s))
    assert tool["type"] == "web_search" and tool["search_context_size"] == "low"


def test_news_agent_without_search_tool():
    client = ScriptedChatClient([reply("新聞面結論：無法判斷（無法搜尋）")])
    assert news.web_search_tool(client) is None
    agent = news.create_news_agent(client=client)
    assert "沒有可用的網路搜尋工具" in agent.default_options["instructions"]


async def test_news_agent_runs():
    client = ScriptedChatClient([reply("1. [正面] 營收創高\n- 重大利空：無\n**新聞面結論：正面**（信心：中）")])
    agent = news.create_news_agent(client=client, tools=[])
    r = await agent.run(news.build_prompt("2330", "台積電"))
    assert news.parse_news_verdict(r.text).verdict == "正面"
    assert "台積電" in news.build_prompt("2330", "台積電")


def test_news_instructions():
    assert "絕不捏造" in news.INSTRUCTIONS and "最多搜尋 2 次" in news.INSTRUCTIONS


# ---------------------------------------------------------------------------
# 風控結論解析（保守原則：格式不對就視為否決）
# ---------------------------------------------------------------------------

def test_parse_risk_approved():
    d = risk.parse_risk_decision(f"**風控結論：核准**\n核准單號：{APPROVAL}\n核准股數：1,000")
    assert d.approved and d.approval_id == APPROVAL and d.shares == 1000


@pytest.mark.parametrize("text", [
    f"**風控結論：否決**\n核准單號：{APPROVAL}",       # 否決時就算有單號也不採用
    "**風控結論：核准**\n核准單號：RA-12345",           # 格式不合法（疑似編造）
    "**風控結論：核准**",                               # 缺少單號
    "我覺得可以買",                                     # 沒有結論
    "",
])
def test_parse_risk_rejected(text):
    d = risk.parse_risk_decision(text)
    assert not d.approved and d.approval_id is None


def test_risk_prompt_and_instructions():
    p = risk.build_prompt("2330", "buy", 1000, "偏多", "中性")
    assert "side=buy" in p and "1000 股" in p
    assert "絕不自行編造" in risk.INSTRUCTIONS and "否決" in risk.INSTRUCTIONS


# ---------------------------------------------------------------------------
# 交易執行
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,status", [
    ("**執行結果：成交**", "成交"),
    ("執行結果：拒單（現金不足）", "拒單"),
    ("執行結果：未下單", "未下單"),
    ("亂講", "未下單"),
])
def test_parse_execution(text, status):
    assert ex.parse_execution(text).status == status


def test_executor_prompt():
    p = ex.build_prompt("2330", "buy", 1000, APPROVAL, "站上月線", "無利空")
    assert APPROVAL in p and "side=buy" in p


async def test_executor_refuses_without_approval():
    calls = []

    def place_order(symbol: str, side: str, shares: int, technical_reason: str, news_reason: str,
                    risk_approval_id: str) -> dict:
        """模擬下單"""
        calls.append(symbol)
        return {}

    client = ScriptedChatClient([reply("缺少風控核准，未下單。\n**執行結果：未下單**")])
    agent = ex.create_executor_agent(client=client, tools=[place_order])
    r = await agent.run("請買進 2330 1000 股")
    assert calls == [] and ex.parse_execution(r.text).status == "未下單"


# ---------------------------------------------------------------------------
# 串接：風控 Agent → 交易執行 Agent（使用真的帳戶邏輯）
# ---------------------------------------------------------------------------

def account_service(tmp_path):
    store = AccountStore(tmp_path / "account.json", 1_000_000)
    return PaperAccountService(store, FakePrices(), acc.AccountRules(), now=Clock())


def service_tools(svc):
    """把模擬帳戶 service 包成 Agent 可呼叫的函數工具（代替 MCP 子行程）。"""

    async def check_order_risk(symbol: str, side: str, shares: int) -> dict:
        """風控檢查"""
        return await svc.check_order_risk(symbol, side, shares)

    async def place_order(symbol: str, side: str, shares: int, technical_reason: str, news_reason: str,
                          risk_approval_id: str) -> dict:
        """模擬下單"""
        return await svc.place_order(symbol, side, shares, technical_reason, news_reason, risk_approval_id)

    return check_order_risk, place_order


async def test_risk_then_execute_with_real_approval(tmp_path):
    svc = account_service(tmp_path)
    check_order_risk, place_order = service_tools(svc)

    # 1) 風控 Agent 呼叫程式檢查，取得真正的核准單號
    risk_client = ScriptedChatClient([tool_call("check_order_risk", symbol="2330", side="buy", shares=1000),
                                      reply("placeholder")])
    risk_agent = risk.create_risk_agent(client=risk_client, tools=[check_order_risk])
    await risk_agent.run(risk.build_prompt("2330", "buy", 1000, "偏多", "中性"))
    approval_id = svc.store.load()["risk_approvals"][0]["id"]
    decision = risk.parse_risk_decision(f"**風控結論：核准**\n核准單號：{approval_id}\n核准股數：1000")
    assert decision.approved

    # 2) 交易執行 Agent 憑單號下單 → 成交
    exec_client = ScriptedChatClient([
        tool_call("place_order", symbol="2330", side="buy", shares=1000, technical_reason="偏多",
                  news_reason="中性", risk_approval_id=decision.approval_id),
        reply("**執行結果：成交**"),
    ])
    exec_agent = ex.create_executor_agent(client=exec_client, tools=[place_order])
    await exec_agent.run(ex.build_prompt("2330", "buy", 1000, decision.approval_id, "偏多", "中性"))
    state = svc.store.load()
    assert state["positions"]["2330"]["shares"] == 1000
    assert state["orders"][-1]["status"] == "filled"


async def test_executor_cannot_bypass_risk_with_fake_id(tmp_path):
    svc = account_service(tmp_path)
    _, place_order = service_tools(svc)
    # 交易執行 Agent（LLM）擅自編造核准單號 → 程式拒單
    exec_client = ScriptedChatClient([
        tool_call("place_order", symbol="2330", side="buy", shares=1000, technical_reason="x",
                  news_reason="x", risk_approval_id=APPROVAL),
        reply("**執行結果：拒單**"),
    ])
    await ex.create_executor_agent(client=exec_client, tools=[place_order]).run("買 2330")
    state = svc.store.load()
    assert state["positions"] == {} and state["orders"][-1]["status"] == "rejected"
    assert "不存在" in state["orders"][-1]["reject_reason"]
