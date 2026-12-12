"""族群（類股題材）與強勢族群計算（純 Python，LLM 只負責解讀與挑選）。

族群強度：以族群成員「今天」（回放：回放日）的漲跌幅計算
- avg_change_pct：成員平均漲跌幅
- up_ratio：上漲家數比例
- strong_count：漲幅 ≥ 3% 的家數
- score = 平均漲跌幅 ＋ (上漲比例 − 0.5) × 2（主要看平均漲幅，上漲家數多再加分）
成員太少（有報價的少於 3 檔）的族群不列入排行，避免單一股票撐起整個族群。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MIN_MEMBERS = 3
STRONG_MOVE_PCT = 3.0
OVERHEATED_CHANGE_PCT = 9.0   # 當日漲幅超過這個值（接近漲停）視為追高風險
OVERHEATED_RSI = 80.0

_NEGATIVE = r"(不要|不想|別|避開|排除|不碰|不買|不考慮)"


def load_themes(path: Path) -> dict[str, list[str]]:
    """讀取族群定義檔；檔案不存在或格式錯誤時回傳空 dict（自動模式改用其他候選來源）。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    themes = data.get("themes", {}) if isinstance(data, dict) else {}
    return {str(k): [str(c).strip() for c in v if str(c).strip()] for k, v in themes.items() if isinstance(v, list)}


def all_members(themes: dict[str, list[str]]) -> list[str]:
    out: list[str] = []
    for codes in themes.values():
        out += [c for c in codes if c not in out]
    return out


def themes_of(code: str, themes: dict[str, list[str]]) -> list[str]:
    return [name for name, codes in themes.items() if code in codes]


def theme_strength(themes: dict[str, list[str]], quotes: dict[str, dict]) -> list[dict]:
    """計算每個族群的強度並依分數排序（高到低）。quotes：代號 → 含 change_pct 的報價。"""
    ranking = []
    for name, codes in themes.items():
        moves = {c: quotes[c]["change_pct"] for c in codes
                 if c in quotes and quotes[c].get("change_pct") is not None}
        if len(moves) < MIN_MEMBERS:
            continue
        avg = sum(moves.values()) / len(moves)
        up = sum(1 for v in moves.values() if v > 0) / len(moves)
        leaders = sorted(moves, key=moves.get, reverse=True)
        ranking.append({
            "theme": name,
            "members_quoted": len(moves),
            "avg_change_pct": round(avg, 2),
            "up_ratio": round(up, 2),
            "strong_count": sum(1 for v in moves.values() if v >= STRONG_MOVE_PCT),
            "score": round(avg + (up - 0.5) * 2, 2),
            "leaders": [{"symbol": c, "name": quotes[c].get("name"), "change_pct": moves[c]} for c in leaders],
        })
    ranking.sort(key=lambda t: t["score"], reverse=True)
    return ranking


def theme_candidates(ranking: list[dict], top_themes: int, per_theme: int,
                     include: set[str] = frozenset()) -> dict[str, str]:
    """強勢族群（前 top_themes 名、且平均上漲）＋使用者指定族群 → 代號：來源說明。

    每個族群取漲幅前 per_theme 名，但跳過當日漲幅已過大（追高風險）的成員。
    """
    picked: dict[str, str] = {}
    strong = [t for t in ranking[:top_themes] if t["avg_change_pct"] > 0]
    chosen = strong + [t for t in ranking if t["theme"] in include and t not in strong]
    for t in chosen:
        label = f"強勢族群：{t['theme']}" if t in strong else f"偏好族群：{t['theme']}"
        n = 0
        for m in t["leaders"]:
            if n >= per_theme:
                break
            if m["change_pct"] >= OVERHEATED_CHANGE_PCT:
                continue
            picked.setdefault(m["symbol"], label)
            n += 1
    return picked


def preference_themes(preferences: str, themes: dict[str, list[str]]) -> tuple[set[str], set[str]]:
    """從偏好文字找出「想要」與「排除」的族群（只比對族群名稱）。

    例：「偏好記憶體，不要碰航運」→ ({"記憶體"}, {"航運"})
    """
    text = preferences or ""
    wanted, excluded = set(), set()
    for name in themes:
        if name not in text:
            continue
        if re.search(_NEGATIVE + r"[^，。,；;！!]*" + re.escape(name), text):
            excluded.add(name)
        else:
            wanted.add(name)
    return wanted, excluded


def is_overheated(row: dict) -> bool:
    return (row.get("change_pct") or 0) >= OVERHEATED_CHANGE_PCT or (row.get("rsi14") or 0) >= OVERHEATED_RSI


def ranking_md(ranking: list[dict], limit: int = 5) -> str:
    """強勢族群排行（一行一個族群）。"""
    lines = []
    for i, t in enumerate(ranking[:limit], 1):
        leaders = "、".join(f"{m['name'] or m['symbol']} {m['change_pct']:+.2f}%" for m in t["leaders"][:3])
        lines.append(f"{i}. {t['theme']}：平均 {t['avg_change_pct']:+.2f}%，"
                     f"上漲 {round(t['up_ratio'] * t['members_quoted'])}/{t['members_quoted']} 檔（{leaders}）")
    return "\n".join(lines)
