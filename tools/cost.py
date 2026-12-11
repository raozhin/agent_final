"""模型用量與花費估算（純計算，方便單元測試）。

價格以「每 100 萬 token 美元」設定在 config（PRICE_*），預設為 gpt-5-mini 的牌價；
實際帳單以 Azure 入口網站為準，這裡只做估算與預算控管。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prices:
    input_per_1m: float = 0.25          # 一般輸入
    cached_input_per_1m: float = 0.025  # 命中快取的輸入
    output_per_1m: float = 2.00         # 輸出（含推理 token）
    web_search_per_1k: float = 10.0     # 網路搜尋工具，每 1000 次呼叫


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    web_search_calls: int = 0


def _int(d: dict, *keys: str) -> int:
    """依序找第一個有值的欄位（不同模型供應商的欄位名稱不同）。"""
    for k in keys:
        v = d.get(k)
        if v:
            return int(v)
    return 0


def usage_from_details(details: dict | None, web_search_calls: int = 0) -> Usage:
    """把 MAF 的 usage_details 轉成 Usage。"""
    d = dict(details or {})
    inp = _int(d, "input_token_count")
    out = _int(d, "output_token_count")
    return Usage(
        input_tokens=inp,
        cached_input_tokens=min(inp, _int(d, "openai.cached_input_tokens", "cache_read_input_token_count")),
        output_tokens=out,
        reasoning_tokens=_int(d, "openai.reasoning_tokens", "reasoning_output_token_count"),
        total_tokens=_int(d, "total_token_count") or inp + out,
        web_search_calls=web_search_calls,
    )


def estimate_cost(u: Usage, p: Prices) -> float:
    """估算花費（美元）。推理 token 已包含在輸出 token 中，不重複計算。"""
    uncached = u.input_tokens - u.cached_input_tokens
    cost = (uncached * p.input_per_1m + u.cached_input_tokens * p.cached_input_per_1m
            + u.output_tokens * p.output_per_1m) / 1_000_000
    cost += u.web_search_calls * p.web_search_per_1k / 1000
    return round(cost, 6)
