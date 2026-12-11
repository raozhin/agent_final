"""新聞分析結果的每日快取（降低網路搜尋費用）。

新聞在盤中變化不大，同一檔股票「同一天」只讓新聞 Agent 搜尋一次，之後直接沿用：
- 即時模式：以當天日期為鍵
- 回放模式：以回放日為鍵（推進到下一天就會重新分析）
只快取有明確結論的結果（「無法判斷」或未完成的不快取，下次會重試）。
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from mcp_servers.filelock import exclusive_lock
from mcp_servers.twstock_data.market_hours import now_tpe

KEEP_DAYS = 7   # 只保留最近幾天的快取，避免檔案無限變大


class NewsCache:
    def __init__(self, path: Path, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled

    @classmethod
    def from_settings(cls) -> "NewsCache":
        from config import DATA_DIR, settings

        return cls(DATA_DIR / "news_cache.json", settings.news_cache_enabled)

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _key(symbol: str, day: date | None) -> tuple[str, str]:
        return (day or now_tpe().date()).isoformat(), symbol

    def get(self, symbol: str, day: date | None = None) -> str | None:
        if not self.enabled:
            return None
        d, s = self._key(symbol, day)
        return self._load().get(d, {}).get(s)

    def put(self, symbol: str, text: str, day: date | None = None) -> None:
        if not self.enabled or not text:
            return
        d, s = self._key(symbol, day)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(self.path.with_name(self.path.name + ".lock")):
            data = self._load()
            data.setdefault(d, {})[s] = text
            for old in sorted(data)[:-KEEP_DAYS]:
                del data[old]
            self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


_cache: NewsCache | None = None


def get_news_cache() -> NewsCache:
    global _cache
    if _cache is None:
        _cache = NewsCache.from_settings()
    return _cache


def set_news_cache(cache: NewsCache | None) -> None:
    global _cache
    _cache = cache
