"""技術分析 Agent 與模型 client 工廠的單元測試（全部使用假 LLM，不呼叫 API）。"""

import pytest
from agent_framework import MCPStdioTool

from agents import llm
from agents import technical_analyst as ta
from agents.mcp_tools import PAPER_ACCOUNT_SERVER, TWSTOCK_SERVER, paper_account_tool, twstock_data_tool
from config import Settings
from tests.fakes import ScriptedChatClient, reply, tool_call

GOOD_REPLY = """### 2330 台積電 技術面
- 趨勢：收盤 2010 低於 MA20 2167.5
- 動能：RSI 34.56，K 16.83 進入超賣
- 波動與量能：%B 0.07
- 關鍵訊號：kd_oversold

**技術面結論：偏空**（信心：中）
理由：均線空頭排列。"""


def fake_indicator_tool(calls):
    def get_indicators(symbol: str) -> dict:
        """取得技術指標快照。"""
        calls.append(symbol)
        return {"ok": True, "indicators": {"close": 2010.0, "rsi14": 34.56}}

    return get_indicators


# ---------------------------------------------------------------------------
# Agent 流程
# ---------------------------------------------------------------------------

async def test_agent_calls_tool_then_answers():
    calls = []
    client = ScriptedChatClient([tool_call("get_indicators", symbol="2330"), reply(GOOD_REPLY)])
    agent = ta.create_technical_agent(client=client, tools=[fake_indicator_tool(calls)])

    result = await agent.run(ta.build_prompt("2330"))

    assert calls == ["2330"]                         # Agent 確實透過工具取數字
    assert ta.parse_verdict(result.text).verdict == "偏空"
    assert result.usage_details["total_token_count"] == 370  # 兩次呼叫的用量加總
    # 第二次呼叫 LLM 時，訊息中要包含工具結果
    assert [m.role for m in client.requests[1]][-1] == "tool"


async def test_agent_streaming_emits_tool_events():
    client = ScriptedChatClient([tool_call("get_indicators", symbol="2330"), reply(GOOD_REPLY)])
    agent = ta.create_technical_agent(client=client, tools=[fake_indicator_tool([])])

    stream = agent.run(ta.build_prompt("2330"), stream=True)
    types = [c.type async for u in stream for c in u.contents]
    final = await stream.get_final_response()

    assert "function_call" in types and "function_result" in types and "text" in types
    assert "偏空" in final.text


async def test_agent_stops_at_max_rounds():
    # 模型一直要求呼叫工具：達到回合上限後必須停止，不能無限迴圈
    s = Settings(max_agent_rounds=2)
    script = [tool_call("get_indicators", call_id=f"c{i}", symbol="2330") for i in range(10)]
    client = ScriptedChatClient(script, function_invocation_configuration=llm.invocation_limits(s))
    agent = ta.create_technical_agent(client=client, tools=[fake_indicator_tool([])])

    result = await agent.run("x")

    assert len(client.requests) <= 3
    assert ta.parse_verdict(result.text or ta.INCOMPLETE_MESSAGE).verdict == "無法判斷"


def test_instructions_forbid_self_calculation():
    assert "不要自行計算" in ta.INSTRUCTIONS
    assert "技術面結論" in ta.INSTRUCTIONS


def test_build_prompt():
    assert "2330" in ta.build_prompt("2330")
    assert "量能" in ta.build_prompt("2330", "量能如何？")


# ---------------------------------------------------------------------------
# 結論解析
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,verdict,conf", [
    (GOOD_REPLY, "偏空", "中"),
    ("**技術面結論：偏多**（信心：高）", "偏多", "高"),
    ("技術面結論: 中性", "中性", None),
    ("技術面結論：**無法判斷**", "無法判斷", None),
    ("隨便亂講", "無法判斷", None),
    ("", "無法判斷", None),
])
def test_parse_verdict(text, verdict, conf):
    v = ta.parse_verdict(text)
    assert (v.verdict, v.confidence) == (verdict, conf)


# ---------------------------------------------------------------------------
# 模型 client 工廠
# ---------------------------------------------------------------------------

def azure_settings(**kw):
    base = dict(model_provider="azure", azure_endpoint="https://x.openai.azure.com/openai/v1",
                azure_api_key="k", azure_deployment="gpt-5-mini")
    return Settings(**{**base, **kw})


def test_azure_client_uses_mini_by_default():
    from agent_framework.openai import OpenAIChatClient

    client = llm.create_chat_client("worker", azure_settings())
    assert isinstance(client, OpenAIChatClient)
    assert llm.describe_model("orchestrator", azure_settings()) == "Azure OpenAI / gpt-5-mini"


def test_orchestrator_can_use_stronger_model():
    s = azure_settings(azure_orchestrator_deployment="gpt-5")
    assert llm.describe_model("orchestrator", s) == "Azure OpenAI / gpt-5"
    assert llm.describe_model("worker", s) == "Azure OpenAI / gpt-5-mini"


def test_azure_missing_settings_raises():
    with pytest.raises(llm.LLMConfigError, match="AZURE_OPENAI_API_KEY"):
        llm.create_chat_client("worker", azure_settings(azure_api_key=""))


def test_ollama_client():
    from agent_framework.ollama import OllamaChatClient

    s = Settings(model_provider="ollama", ollama_model="qwen2.5:7b")
    assert isinstance(llm.create_chat_client("worker", s), OllamaChatClient)
    assert llm.describe_model("worker", s) == "Ollama / qwen2.5:7b"


def test_invalid_role():
    with pytest.raises(ValueError):
        llm.create_chat_client("boss", azure_settings())


def test_invocation_limits():
    assert llm.invocation_limits(Settings(max_agent_rounds=5)) == {"max_iterations": 5, "max_function_calls": 10}


# ---------------------------------------------------------------------------
# MCP 連線設定（不實際啟動子行程）
# ---------------------------------------------------------------------------

def test_mcp_tool_factories():
    assert TWSTOCK_SERVER.exists() and PAPER_ACCOUNT_SERVER.exists()
    data = twstock_data_tool(["get_indicators"])
    assert isinstance(data, MCPStdioTool) and data.name == "twstock_data"
    account = paper_account_tool()
    assert account.name == "paper_account"
