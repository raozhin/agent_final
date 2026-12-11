"""模擬帳戶的 JSON 存檔。

- 檔案不存在時自動以初始資金建立新帳戶
- 寫入時先寫暫存檔，再以 os.replace 原子性取代，避免寫到一半當機造成檔案損毀
- 檔案損毀時不會自動覆蓋（保護交易紀錄），而是丟出 AccountStoreError 提示使用者處理
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from mcp_servers.twstock_data.market_hours import now_tpe

SCHEMA_VERSION = 1


class AccountStoreError(Exception):
    """帳戶檔讀寫失敗。"""


def new_state(initial_cash: float, now: datetime | None = None) -> dict:
    """建立一個全新的帳戶狀態。"""
    if initial_cash <= 0:
        raise ValueError("初始資金必須大於 0")
    return {
        "version": SCHEMA_VERSION,
        "created_at": (now or now_tpe()).strftime("%Y-%m-%d %H:%M:%S"),
        "initial_cash": float(initial_cash),
        "cash": float(initial_cash),
        "realized_pnl": 0.0,
        # positions：{代號: {"name", "shares", "avg_cost"}}，avg_cost 含買進手續費
        "positions": {},
        # orders：所有委託紀錄（成交與被拒絕的都記），每筆都附理由
        "orders": [],
    }


class AccountStore:
    def __init__(self, path: str | Path, initial_cash: float):
        self.path = Path(path)
        self.initial_cash = initial_cash

    def load(self) -> dict:
        if not self.path.exists():
            state = new_state(self.initial_cash)
            self.save(state)
            return state
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AccountStoreError(
                f"帳戶檔 {self.path} 無法讀取或已損毀（{exc}）。請手動檢查或備份後刪除該檔重新建立。"
            ) from exc
        if not isinstance(state, dict) or state.get("version") != SCHEMA_VERSION:
            raise AccountStoreError(f"帳戶檔 {self.path} 版本不符，請備份後刪除重建。")
        return state

    def save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # 原子性取代

    def reset(self, initial_cash: float | None = None) -> dict:
        """重設帳戶（舊檔會先備份成 .bak-時間戳記）。只給程式／UI 使用，不開放給 Agent。"""
        if self.path.exists():
            stamp = now_tpe().strftime("%Y%m%d-%H%M%S")
            os.replace(self.path, self.path.with_name(f"{self.path.name}.bak-{stamp}"))
        state = new_state(initial_cash or self.initial_cash)
        self.save(state)
        return state
