"""共用的 HTTP 工具：以 httpx 非同步取得 JSON。

測試時會以假的 fetch_json 取代，不實際連網。
"""

from __future__ import annotations

import httpx

DEFAULT_TIMEOUT = 10.0
# 使用一般瀏覽器 User-Agent；mis.twse 對沒有 UA 的請求可能拒絕
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}


async def fetch_json(url: str, params: dict | None = None, timeout: float = DEFAULT_TIMEOUT) -> object:
    """GET 一個網址並解析 JSON；HTTP 錯誤或逾時會丟出 httpx 例外，由呼叫端處理。"""
    async with httpx.AsyncClient(headers=HEADERS, timeout=timeout, follow_redirects=True) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp.json()
