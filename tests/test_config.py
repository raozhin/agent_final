"""config.py 的單元測試：確認環境變數解析正確（不呼叫任何 API）。"""

import pytest

import config


def test_defaults_when_env_empty(monkeypatch):
    # 清空相關環境變數，確認預設值
    for name in ("MODEL_PROVIDER", "MODE", "BUDGET_LIMIT_USD", "REQUIRE_ORDER_CONFIRMATION"):
        monkeypatch.delenv(name, raising=False)
    s = config.load_settings()
    assert s.model_provider == "azure"
    assert s.mode == "replay"
    assert s.budget_limit_usd == 90.0
    assert s.require_order_confirmation is True


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("MODE", "LIVE")
    monkeypatch.setenv("BUDGET_LIMIT_USD", "12.5")
    monkeypatch.setenv("REQUIRE_ORDER_CONFIRMATION", "false")
    s = config.load_settings()
    assert s.model_provider == "ollama"
    assert s.mode == "live"
    assert s.budget_limit_usd == 12.5
    assert s.require_order_confirmation is False


def test_invalid_mode_raises(monkeypatch):
    monkeypatch.setenv("MODE", "realtime")
    with pytest.raises(ValueError):
        config.load_settings()


def test_orchestrator_falls_back_to_mini():
    s = config.Settings(azure_deployment="gpt-mini")
    assert s.orchestrator_deployment == "gpt-mini"
    s2 = config.Settings(azure_deployment="gpt-mini", azure_orchestrator_deployment="gpt-big")
    assert s2.orchestrator_deployment == "gpt-big"


def test_api_key_not_in_repr():
    s = config.Settings(azure_api_key="secret-key")
    assert "secret-key" not in repr(s)


def test_missing_azure_settings():
    s = config.Settings()
    assert set(s.missing_azure_settings()) == {
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_CHAT_DEPLOYMENT_NAME",
    }
