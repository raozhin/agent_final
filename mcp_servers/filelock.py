"""跨 process 的檔案鎖（Windows 用 msvcrt，其他系統用 fcntl）。

用途：
- 兩個 MCP Server 共用 mis.twse 的限速狀態檔
- 多個 Agent 各自啟動的模擬帳戶 Server process 同時讀寫帳戶檔時，避免互相覆蓋
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator


def lock_file(f: IO[bytes]) -> None:
    """取得檔案的獨佔鎖（會等待其他 process 釋放）。"""
    if sys.platform == "win32":
        import msvcrt

        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError:  # LK_LOCK 約 10 秒後仍拿不到會丟例外，繼續等
                continue
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX)


def unlock_file(f: IO[bytes]) -> None:
    if sys.platform == "win32":
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


@contextmanager
def exclusive_lock(lock_path: str | Path) -> Iterator[None]:
    """以獨立的 .lock 檔作為鎖：with exclusive_lock(path): ...（離開區塊自動解鎖）。"""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        lock_file(f)
        try:
            yield
        finally:
            unlock_file(f)
