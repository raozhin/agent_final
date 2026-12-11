"""用量紀錄與預算上限（CLAUDE.md：模型預算控管）。

- UsageMiddleware：掛在每個 Agent 上的 MAF ChatMiddleware，「每一次」呼叫模型都會經過
  （包含工具迴圈中的每一輪、串流與非串流），因此不會漏記：
  1. 呼叫前：檢查累計花費是否已達上限，達到就丟出 BudgetExceededError，不呼叫模型
  2. 呼叫後：把 token 用量與估算花費寫入 data/usage_log.csv
- UsageLedger：CSV 紀錄（跨 process 加鎖附加寫入），並提供累計花費查詢

預算只限制 Azure（MODEL_PROVIDER=ollama 時花費記為 0，不受上限影響）。
"""

from __future__ import annotations

import csv
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from agent_framework import ChatContext, ChatMiddleware

from mcp_servers.filelock import exclusive_lock
from mcp_servers.twstock_data.market_hours import now_tpe
from tools.cost import Prices, Usage, estimate_cost, usage_from_details

logger = logging.getLogger(__name__)

FIELDS = ["time", "provider", "model", "agent", "input_tokens", "cached_input_tokens", "output_tokens",
          "reasoning_tokens", "total_tokens", "web_search_calls", "cost_usd"]


class BudgetExceededError(Exception):
    """累計花費已達設定上限，停止呼叫模型。"""


@dataclass
class UsageRecord:
    time: str
    provider: str
    model: str
    agent: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    web_search_calls: int
    cost_usd: float


class UsageLedger:
    """data/usage_log.csv 的讀寫。累計花費依檔案修改時間快取，避免每次呼叫都重讀整個檔案。"""

    def __init__(self, path: Path, budget_limit_usd: float, prices: Prices, provider: str = "azure"):
        self.path = Path(path)
        self.budget_limit_usd = budget_limit_usd
        self.prices = prices
        self.provider = provider
        self._cache: tuple[float, float] | None = None   # (mtime, total)

    @classmethod
    def from_settings(cls, s=None) -> "UsageLedger":
        from config import USAGE_LOG_PATH, settings

        s = s or settings
        prices = Prices(s.price_input_per_1m, s.price_cached_input_per_1m, s.price_output_per_1m,
                        s.price_web_search_per_1k)
        return cls(USAGE_LOG_PATH, s.budget_limit_usd, prices, s.model_provider)

    # ---- 寫入 ----
    def record(self, agent: str, model: str, usage: Usage, now: datetime | None = None) -> UsageRecord:
        cost = estimate_cost(usage, self.prices) if self.provider == "azure" else 0.0
        rec = UsageRecord(time=(now or now_tpe()).strftime("%Y-%m-%d %H:%M:%S"), provider=self.provider,
                          model=model, agent=agent, input_tokens=usage.input_tokens,
                          cached_input_tokens=usage.cached_input_tokens, output_tokens=usage.output_tokens,
                          reasoning_tokens=usage.reasoning_tokens,
                          total_tokens=usage.total_tokens or usage.input_tokens + usage.output_tokens,
                          web_search_calls=usage.web_search_calls, cost_usd=cost)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(self.path.with_name(self.path.name + ".lock")):
            new_file = not self.path.exists() or self.path.stat().st_size == 0
            with self.path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(asdict(rec))
        return rec

    # ---- 查詢 ----
    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def total_cost(self) -> float:
        if not self.path.exists():
            return 0.0
        mtime = self.path.stat().st_mtime
        if self._cache and self._cache[0] == mtime:
            return self._cache[1]
        total = round(sum(float(r.get("cost_usd") or 0) for r in self.records()), 6)
        self._cache = (mtime, total)
        return total

    def remaining(self) -> float:
        return round(self.budget_limit_usd - self.total_cost(), 6)

    def exceeded(self) -> bool:
        return self.provider == "azure" and self.total_cost() >= self.budget_limit_usd

    def summary(self) -> dict:
        recs = self.records()
        by_agent: dict[str, dict] = {}
        for r in recs:
            a = by_agent.setdefault(r["agent"], {"calls": 0, "tokens": 0, "cost_usd": 0.0})
            a["calls"] += 1
            a["tokens"] += int(r["total_tokens"] or 0)
            a["cost_usd"] = round(a["cost_usd"] + float(r["cost_usd"] or 0), 6)
        total = self.total_cost()
        return {
            "calls": len(recs),
            "tokens": sum(int(r["total_tokens"] or 0) for r in recs),
            "total_cost_usd": total,
            "budget_limit_usd": self.budget_limit_usd,
            "used_pct": round(total / self.budget_limit_usd * 100, 2) if self.budget_limit_usd else 0.0,
            "exceeded": self.exceeded(),
            "by_agent": by_agent,
        }


# 全程式共用一個 ledger；測試時以 set_ledger() 換成暫存檔
_ledger: UsageLedger | None = None


def get_ledger() -> UsageLedger:
    global _ledger
    if _ledger is None:
        _ledger = UsageLedger.from_settings()
    return _ledger


def set_ledger(ledger: UsageLedger | None) -> None:
    global _ledger
    _ledger = ledger


def budget_message(ledger: UsageLedger | None = None) -> str:
    ledger = ledger or get_ledger()
    return (f"模型預算已用完：累計估算花費 ${ledger.total_cost():.2f}，已達上限 ${ledger.budget_limit_usd:.2f}。"
            "已停止呼叫 Azure OpenAI；如需繼續，請調整 .env 的 BUDGET_LIMIT_USD，或改用 MODEL_PROVIDER=ollama。")


def _count_web_search_calls(response) -> int:
    """計算回應中網路搜尋工具的呼叫次數（另外計費）。

    包含 search（搜尋）與 open_page（開網頁）等動作；max_tool_calls 只限制搜尋次數，
    這裡全部計入是偏保守（高估）的估算，對預算控管較安全。

    MAF 會把 OpenAI 的 web_search_call 轉成 type="search_tool_call"、tool_name="web_search" 的內容。
    """
    ids = set()
    for m in getattr(response, "messages", None) or []:
        for c in m.contents:
            if getattr(c, "type", "") == "search_tool_call" and getattr(c, "tool_name", "") == "web_search":
                ids.add(getattr(c, "call_id", None) or id(c))
    return len(ids)


class UsageMiddleware(ChatMiddleware):
    """每次呼叫模型：先檢查預算，再記錄用量。"""

    def __init__(self, agent_name: str, ledger: UsageLedger | None = None):
        self.agent_name = agent_name
        self._ledger = ledger

    @property
    def ledger(self) -> UsageLedger:
        return self._ledger or get_ledger()

    def _model(self, context: ChatContext) -> str:
        return str((context.options or {}).get("model") or getattr(context.client, "model", None)
                   or getattr(context.client, "model_id", None) or "")

    def _record(self, context: ChatContext, response) -> None:
        try:
            usage = usage_from_details(getattr(response, "usage_details", None), _count_web_search_calls(response))
            self.ledger.record(self.agent_name, self._model(context), usage)
        except Exception:   # 記錄失敗不能讓交易流程中斷
            logger.warning("用量紀錄寫入失敗", exc_info=True)

    async def process(self, context: ChatContext, call_next) -> None:
        if self.ledger.exceeded():
            raise BudgetExceededError(budget_message(self.ledger))
        if context.stream:
            def _on_final(response):
                self._record(context, response)
                return response

            context.stream_result_hooks.append(_on_final)
            await call_next()
        else:
            await call_next()
            self._record(context, context.result)


def usage_middleware(agent_name: str) -> list[ChatMiddleware]:
    """給 Agent(middleware=...) 用。"""
    return [UsageMiddleware(agent_name)]
