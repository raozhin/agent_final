"""模型 client 工廠：依 MODEL_PROVIDER 建立 Azure OpenAI 或 Ollama 的 chat client。

- Azure OpenAI：沿用課堂範例寫法 OpenAIChatClient(base_url, api_key, model)
- Ollama：備案（斷網或額度用完時）
- 每個 client 都設定 function_invocation_configuration，限制 Agent 迴圈的
  最大回合數與工具呼叫次數，避免無限迴圈燒錢
"""

from __future__ import annotations

from agent_framework import FunctionInvocationConfiguration

from config import Settings, settings as default_settings


class LLMConfigError(Exception):
    """模型設定錯誤（例如缺少 Azure 金鑰）。"""


def invocation_limits(s: Settings) -> FunctionInvocationConfiguration:
    """Agent 迴圈上限。

    - max_iterations：與 LLM 來回的最多次數（每次可能呼叫多個工具）
    - max_function_calls：單次請求最多呼叫幾次工具；達到上限時 MAF 會強制模型直接回答
    """
    return {
        "max_iterations": s.max_agent_rounds,
        "max_function_calls": s.max_agent_rounds * 2,
    }


def create_chat_client(role: str = "worker", s: Settings | None = None):
    """建立 chat client。

    role：
    - "worker"：子 Agent（技術分析、新聞、風控、交易執行），一律使用 mini 模型
    - "orchestrator"：協調者；有設定 AZURE_OPENAI_ORCHESTRATOR_DEPLOYMENT_NAME 才會換成較強模型
    """
    s = s or default_settings
    if role not in ("worker", "orchestrator"):
        raise ValueError(f"role 必須是 worker 或 orchestrator，收到 {role!r}")
    limits = invocation_limits(s)

    if s.model_provider == "azure":
        missing = s.missing_azure_settings()
        if missing:
            raise LLMConfigError(f"缺少 Azure OpenAI 設定：{', '.join(missing)}（請檢查 .env）")
        from agent_framework.openai import OpenAIChatClient

        model = s.orchestrator_deployment if role == "orchestrator" else s.azure_deployment
        return OpenAIChatClient(
            base_url=s.azure_endpoint,
            api_key=s.azure_api_key,
            model=model,
            function_invocation_configuration=limits,
        )

    # MODEL_PROVIDER=ollama（備案）
    from agent_framework.ollama import OllamaChatClient

    return OllamaChatClient(
        host=s.ollama_host,
        model=s.ollama_model,
        function_invocation_configuration=limits,
    )


def describe_model(role: str = "worker", s: Settings | None = None) -> str:
    """回傳目前使用的模型名稱（顯示在介面上）。"""
    s = s or default_settings
    if s.model_provider == "azure":
        name = s.orchestrator_deployment if role == "orchestrator" else s.azure_deployment
        return f"Azure OpenAI / {name}"
    return f"Ollama / {s.ollama_model}"
