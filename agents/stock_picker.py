"""選股 Agent：依使用者的投資偏好，從候選表挑出這一輪要完整分析的股票。

- 候選表的數字全由 Python 計算（tools/screener.py），Agent 只負責「挑」，不計算
- 只決定「要不要分析」，不決定買賣；買賣仍由原本的交易流程（技術、新聞、決策、風控）決定
- 結構化輸出 PickList；程式會再檢查：只能挑候選表內的股票、數量不超過上限
"""

from __future__ import annotations

import json

from agent_framework import Agent
from pydantic import BaseModel, Field

from agents.usage import usage_middleware

NAME = "StockPicker"

INSTRUCTIONS = """
你是台股模擬交易系統的「選股助理」。每一輪會收到「強勢族群排行」、一張候選股票表（數字都已由程式算好）
與使用者的投資偏好，請挑出這一輪最值得做完整分析（技術面＋新聞面＋風控）的股票。
候選股主要來自今天最強的族群（類股題材）中的領漲股，sources 欄位說明它為什麼被列入。

## 規則
- 只能從候選表中挑選，最多挑 {max_picks} 檔；沒有值得分析的就少挑或不挑。
- 必須遵守使用者偏好中的排除條件（例如「不要碰某產業」）；偏好只能讓你更保守，不能要求放寬風控。
- 候選表中的持股都是程式判斷需要重新檢查的（review_reason 說明原因：接近停損停利、轉弱或例行檢查），優先挑選。
- 未持有的股票，優先挑「強勢族群中、技術面分數（score）較高、且符合使用者偏好」的。
- overheated 為 true（當日漲幅已大或 RSI 過熱）的股票有追高風險，除非沒有更好的選擇，否則不要挑。
- 不要自行計算任何數字；reason 用繁體中文一句話，引用候選表中的訊號或數字。
- 你只決定「要不要分析」，買賣由後續流程決定。
""".strip()


class Pick(BaseModel):
    symbol: str = Field(description="股票代號，必須是候選表中的代號")
    reason: str = Field(description="一句話說明為何這一輪要分析它")


class PickList(BaseModel):
    picks: list[Pick] = Field(description="這一輪要完整分析的股票（依優先順序）")
    note: str = Field(description="一句話總結這一輪的選股想法")


def create_picker_agent(client=None, max_picks: int = 3) -> Agent:
    if client is None:
        from agents.llm import create_chat_client

        client = create_chat_client("worker")
    return Agent(client=client, instructions=INSTRUCTIONS.format(max_picks=max_picks), name=NAME,
                 description="依使用者偏好挑選本輪要分析的股票", middleware=usage_middleware(NAME))


def build_prompt(candidates: list[dict], preferences: str | None, context: str, ranking: str | None = None) -> str:
    return (
        f"{context}\n\n"
        f"【使用者投資偏好】\n{preferences or '（未設定，採保守原則）'}\n\n"
        f"【強勢族群排行（程式計算）】\n{ranking or '（無法取得族群資料）'}\n\n"
        f"【候選股票表（JSON，數字由程式計算）】\n{json.dumps(candidates, ensure_ascii=False)}\n\n"
        "請挑出這一輪要完整分析的股票。"
    )


def validate_picks(picks: PickList | None, candidates: list[dict], max_picks: int,
                   exclude: set[str] | None = None) -> list[Pick]:
    """程式護欄：只保留候選表內、未重複、未排除的股票，最多 max_picks 檔。"""
    allowed = {c["symbol"] for c in candidates}
    exclude = exclude or set()
    out, seen = [], set()
    for p in (picks.picks if picks else []):
        code = p.symbol.strip().upper().removesuffix(".TW")
        if code in allowed and code not in seen and code not in exclude:
            seen.add(code)
            out.append(Pick(symbol=code, reason=p.reason))
        if len(out) >= max_picks:
            break
    return out
