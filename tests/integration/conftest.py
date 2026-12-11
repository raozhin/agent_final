"""Azure OpenAI 整合測試的共用設定。

- 只有執行 `pytest -m azure` 才會跑（pytest.ini 預設排除 azure 標記），平常的單元測試不呼叫 API
- 使用回放模式與固定回放日，結果較可重現；回放資料與模擬帳戶都複製到暫存資料夾，不動到正式檔案
- 用量照常寫入正式的 data/usage_log.csv（這是真實花費，要算進預算）
- 單次整合測試設花費上限 INTEGRATION_BUDGET_USD（預設 0.5 美元），超過就跳過剩下的測試
"""

from __future__ import annotations

import os
import shutil
from datetime import date

import pytest

import config
from agents import usage

REPLAY_DATE = os.getenv("INTEGRATION_REPLAY_DATE", "2026-11-12")
SESSION_BUDGET_USD = float(os.getenv("INTEGRATION_BUDGET_USD", "0.5"))

_spent: dict[str, float] = {}


def pytest_collection_modifyitems(items):
    for item in items:
        if "tests" + os.sep + "integration" in str(item.fspath):
            item.add_marker(pytest.mark.azure)


@pytest.fixture(scope="session")
def azure_ready():
    """確認 Azure 設定齊全且回放資料已下載，否則整批跳過。"""
    s = config.settings
    if s.model_provider != "azure":
        pytest.skip("MODEL_PROVIDER 不是 azure")
    missing = s.missing_azure_settings()
    if missing:
        pytest.skip(f"缺少 Azure 設定：{', '.join(missing)}")
    if not any(config.REPLAY_DIR.glob("*.csv")):
        pytest.skip("尚未下載回放資料：python -m mcp_servers.twstock_data.replay download")
    ledger = usage.UsageLedger.from_settings()
    _spent["start"] = ledger.total_cost()
    yield ledger
    spent = ledger.total_cost() - _spent["start"]
    print(f"\n[整合測試] 本次估算花費 ${spent:.4f}（累計 ${ledger.total_cost():.4f} / ${ledger.budget_limit_usd:.2f}）")


@pytest.fixture(autouse=True)
def isolated_usage_ledger(azure_ready):
    """覆寫單元測試的暫存紀錄檔：整合測試是真實花費，記到正式紀錄檔；並檢查本次花費上限。"""
    spent = azure_ready.total_cost() - _spent["start"]
    if spent >= SESSION_BUDGET_USD:
        pytest.skip(f"整合測試本次花費已達上限 ${SESSION_BUDGET_USD}")
    usage.set_ledger(azure_ready)
    yield azure_ready
    usage.set_ledger(None)


@pytest.fixture
def replay_env(tmp_path, monkeypatch):
    """回放模式 + 暫存的回放資料與模擬帳戶（MCP 子行程透過環境變數繼承同一組設定）。"""
    from mcp_servers.twstock_data.replay import ReplayData

    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    for f in config.REPLAY_DIR.iterdir():
        if f.suffix in (".csv", ".json") and f.name != "clock.json":
            shutil.copy(f, replay_dir / f.name)
    data = ReplayData(replay_dir)
    data.set_date(date.fromisoformat(REPLAY_DATE))

    account = tmp_path / "paper_account.json"
    monkeypatch.setenv("REPLAY_DATA_DIR", str(replay_dir))
    monkeypatch.setenv("PAPER_ACCOUNT_PATH", str(account))
    monkeypatch.setattr(config, "REPLAY_DIR", replay_dir)
    monkeypatch.setattr(config, "ACCOUNT_PATH", account)
    old_mode = config.settings.mode
    config.set_mode("replay")
    yield data
    config.set_mode(old_mode)


@pytest.fixture
def account(replay_env):
    from mcp_servers.paper_account.server import PaperAccountService

    return PaperAccountService.default()
