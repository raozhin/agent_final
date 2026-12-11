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


@pytest.fixture(autouse=True)
def isolated_news_cache(tmp_path):
    """每個測試使用獨立的新聞快取檔。"""
    from agents import news_cache

    cache = news_cache.NewsCache(tmp_path / "news_cache.json")
    news_cache.set_news_cache(cache)
    yield cache
    news_cache.set_news_cache(None)
