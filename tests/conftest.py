"""pytest 共用設定。"""

import pytest

from agents import usage
from tools.cost import Prices


@pytest.fixture(autouse=True)
def isolated_usage_ledger(tmp_path):
    """每個測試使用獨立的用量紀錄檔，不寫入正式的 data/usage_log.csv。"""
    ledger = usage.UsageLedger(tmp_path / "usage_log.csv", budget_limit_usd=90.0, prices=Prices())
    usage.set_ledger(ledger)
    yield ledger
    usage.set_ledger(None)
