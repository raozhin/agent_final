"""介面用的文字格式化（純函數，方便單元測試）。

所有數字都直接取自程式結果（模擬帳戶、行情服務），這裡只負責排版。
"""

from __future__ import annotations

MODE_LABELS = {"live": "即時模式（live）", "replay": "歷史回放模式（replay）"}
SIDE_LABELS = {"buy": "買進", "sell": "賣出"}
# 實際成交價格（不是推估）：即時的當盤成交價、回放日收盤價
ACTUAL_PRICE_SOURCES = ("last_trade", "replay_close")

PRICE_SOURCE_LABELS = {
    "last_trade": "成交價",
    "replay_close": "回放日收盤價",
    "mid_quote": "買賣中間價（推估）",
    "best_bid": "最佳買價（推估）",
    "best_ask": "最佳賣價（推估）",
    "prev_close": "昨收（推估）",
    "avg_cost": "均價（無報價）",
}


def money(x: float | int | None) -> str:
    if x is None:
        return "—"
    return f"{x:,.0f}"


def signed(x: float | int | None, suffix: str = "") -> str:
    if x is None:
        return "—"
    return f"{x:+,.2f}{suffix}" if suffix else f"{x:+,.0f}"


def market_status_md(status: dict | None, mode: str) -> str:
    """市場狀態提示；即時模式且非交易時段時建議切換回放。"""
    if not status or not status.get("ok", True):
        return "⚠️ 無法取得市場狀態，若即時報價異常，建議切換到 replay 模式。"
    icon = "🟢" if status.get("is_open") else "🔴"
    message = status.get("message", "")
    if mode == "replay":  # 已在回放模式，拿掉「建議切換 replay」的句子
        message = "".join(f"{x}。" for x in message.split("。") if x and "建議切換 replay" not in x)
    text = f"{icon} {message}"
    if mode == "live" and not status.get("is_open"):
        text += "\n\n> 目前是即時模式但非交易時段，可在左下角「⚙️ 設定」切換為 replay 模式。"
    if status.get("warning"):
        text += f"\n\n（休市日資料：{status['warning']}）"
    return text


def replay_status_md(st: dict | None, error: str | None = None) -> str:
    """回放模式的資料狀態：回放日、資料範圍、可推進天數。"""
    if error or not st:
        return (f"⚠️ 回放資料尚未就緒：{error}\n\n請先在終端機下載：\n"
                "```\npython -m mcp_servers.twstock_data.replay download\n```")
    return (f"⏪ 回放日：**{st['replay_date']}（週{st['weekday']}）**，"
            f"資料範圍 {st['first_date']} ～ {st['last_date']}，還可往後推進 {st['days_remaining']} 個交易日\n\n"
            f"可回放的股票：{'、'.join(st['symbols'])}")


def welcome_md(mode: str, model: str, require_confirmation: bool, status: dict | None,
               replay_md: str | None = None) -> str:
    return "\n".join([
        "# 台股模擬操盤系統",
        "多重 Agent 協作：技術分析、新聞情緒、風控（有否決權）、交易執行。"
        "**只做模擬交易，不連接任何真實券商。**",
        "",
        f"- 模式：{MODE_LABELS.get(mode, mode)}",
        f"- 模型：{model}",
        f"- 下單前人工確認：{'開啟' if require_confirmation else '關閉（自動模式）'}",
        "",
        market_status_md(status, mode),
        *(["", replay_md] if replay_md else []),
        "",
        "可以直接問我（例如「2330 技術面如何？」「幫我看 2884 要不要買」），"
        "或按下方按鈕手動觸發分析、查看持倉。",
    ])


def account_panel_md(acct: dict) -> str:
    """持倉與損益面板。"""
    if not acct.get("ok", True):
        return f"⚠️ 無法讀取帳戶：{acct.get('error')}"
    lines = [
        "### 帳戶總覽",
        "| 項目 | 金額（元） |",
        "|---|---:|",
        f"| 總資產 | {money(acct['equity'])} |",
        f"| 現金 | {money(acct['cash'])} |",
        f"| 持股市值 | {money(acct['market_value'])} |",
        f"| 未實現損益（扣費稅） | {signed(acct['unrealized_pnl_net'])} |",
        f"| 已實現損益 | {signed(acct['realized_pnl'])} |",
        f"| 總報酬率 | {signed(acct['total_return_pct'], '%')} |",
        "",
        f"成交 {acct.get('filled_orders', 0)} 筆、拒單 {acct.get('rejected_orders', 0)} 筆，"
        f"初始資金 {money(acct['initial_cash'])} 元",
        "",
        "### 持股",
    ]
    positions = acct.get("positions") or []
    if not positions:
        lines.append("目前沒有持股。")
    else:
        lines += ["| 代號 | 名稱 | 股數 | 均價 | 現價 | 未實現損益 | 報酬率 |", "|---|---|---:|---:|---:|---:|---:|"]
        for p in positions:
            price = f"{p['price']}" + ("*" if p.get("price_source") not in ACTUAL_PRICE_SOURCES else "")
            lines.append(f"| {p['symbol']} | {p.get('name') or ''} | {p['shares']:,} | {p['avg_cost']} | {price} | "
                         f"{signed(p['net'])} | {signed(p['net_pct'], '%')} |")
        if any(p.get("price_source") not in ACTUAL_PRICE_SOURCES for p in positions):
            lines.append("\n\\* 現價非即時成交價（推估或以均價代替）")
    if acct.get("warning"):
        lines.append(f"\n⚠️ {acct['warning']}")
    return "\n".join(lines)


def orders_md(orders: list[dict], limit: int = 10) -> str:
    """最近委託紀錄（含理由與風控核准單號，核心規則 2）。"""
    if not orders:
        return "### 最近委託\n尚無委託紀錄。"
    lines = ["### 最近委託", "| 時間 | 方向 | 股票 | 股數 | 結果 | 成交價 | 核准單號 |", "|---|---|---|---:|---|---:|---|"]
    for o in list(reversed(orders))[:limit]:
        fill = o.get("fill") or {}
        result = "成交" if o["status"] == "filled" else f"拒單：{o.get('reject_reason') or ''}"
        lines.append(f"| {o['time']} | {SIDE_LABELS.get(o['side'], o['side'])} | {o['symbol']} {o.get('name') or ''} | "
                     f"{o['shares']:,} | {result} | {fill.get('price', '—')} | "
                     f"{(o.get('reasons') or {}).get('risk_approval_id') or '—'} |")
    return "\n".join(lines)


def proposal_md(p: dict) -> str:
    """下單確認的內容。"""
    side = SIDE_LABELS.get(p["side"], p["side"])
    source = PRICE_SOURCE_LABELS.get(p.get("price_source"), p.get("price_source") or "")
    return "\n".join([
        f"### 確認模擬下單：{side} {p['symbol']} {p.get('name') or ''} {p['shares']:,} 股",
        f"- 參考價：{p['price']}（{source}），約 {money(p['price'] * p['shares'])} 元（未含手續費）",
        f"- 技術面：{p.get('technical', '—')}　新聞面：{p.get('news', '—')}",
        f"- 風控核准單號：{p.get('approval_id', '—')}",
        f"- 股數依據：{p.get('size_reason', '程式計算')}",
        "",
        "這是**模擬交易**，不會送出任何真實委託。",
    ])


def positions_risk_md(result: dict) -> str:
    """持股巡檢結果（停損／停利）。"""
    if not result.get("ok", True):
        return f"⚠️ 巡檢失敗：{result.get('error')}"
    positions = result.get("positions") or []
    if not positions:
        return "### 持股巡檢\n目前沒有持股。"
    lines = ["### 持股巡檢", "| 代號 | 股數 | 均價 | 現價 | 損益率 | 狀態 |", "|---|---:|---:|---:|---:|---|"]
    for p in positions:
        state = "🔴 觸發停損" if p.get("stop_loss_triggered") else "🟢 觸發停利" if p.get("take_profit_triggered") else "正常"
        lines.append(f"| {p['symbol']} {p.get('name') or ''} | {p['shares']:,} | {p['avg_cost']} | {p.get('price', '—')} | "
                     f"{signed(p.get('pnl_pct'), '%')} | {state} |")
    lines.append(f"\n停損線 -{result.get('stop_loss_pct')}%、停利線 +{result.get('take_profit_pct')}%（觸發時由程式提出賣出）")
    if result.get("warning"):
        lines.append(f"\n⚠️ {result['warning']}")
    return "\n".join(lines)


def budget_md(summary: dict) -> str:
    """預算使用狀況（一行）。"""
    pct = summary["used_pct"]
    icon = "🔴" if summary["exceeded"] else "🟠" if pct >= 80 else "🟢"
    return (f"{icon} 模型預算：已用 ${summary['total_cost_usd']:.2f} / ${summary['budget_limit_usd']:.2f}"
            f"（{pct:.1f}%）")


def cost_footer(delta_usd: float, summary: dict) -> str:
    """每次回覆後附上的花費提示。"""
    text = f"💲 本次約 ${delta_usd:.4f}｜{budget_md(summary)[2:]}"
    if not summary["exceeded"] and summary["used_pct"] >= 80:
        text += "　⚠️ 已超過預算 80%"
    return text


def usage_detail_md(summary: dict) -> str:
    """用量明細：各 Agent 的呼叫次數、token 與估算花費。"""
    lines = ["### 模型用量明細", budget_md(summary), "",
             f"共 {summary['calls']:,} 次模型呼叫、{summary['tokens']:,} tokens（紀錄檔：data/usage_log.csv）", ""]
    if summary["by_agent"]:
        lines += ["| Agent | 呼叫次數 | tokens | 估算花費 |", "|---|---:|---:|---:|"]
        for name, a in sorted(summary["by_agent"].items(), key=lambda kv: -kv[1]["cost_usd"]):
            lines.append(f"| {name} | {a['calls']:,} | {a['tokens']:,} | ${a['cost_usd']:.4f} |")
    lines.append("\n估算依 .env 的 PRICE_* 設定（含網路搜尋次數）；實際帳單以 Azure 入口網站為準。")
    return "\n".join(lines)


def autopilot_md(state: dict, running: bool, prefs: str, entries: list[dict], settings,
                 theme_names: list[str] | None = None) -> str:
    """自動模式的狀態說明。"""
    mode = state.get("mode")
    lines = ["### 🤖 自動模式",
             f"- 狀態：{'🟢 執行中' if running else '⚪ 未執行'}"
             + (f"（{'回放' if mode == 'replay' else '即時'}，{state.get('status', '')}）" if running else ""),
             f"- 投資偏好：{prefs or '（尚未設定，採保守原則）'}",
             f"- 每輪間隔 {settings.auto_analysis_interval_min} 分鐘、最多分析 {settings.auto_max_picks} 檔；"
             f"即時模式每日花費上限 ${settings.auto_daily_budget_usd:.2f}",
             "- 候選股：持股 ＋ 強勢族群（前 "
             f"{settings.auto_top_themes} 名，每族群取 {settings.auto_theme_members} 檔領漲股，避開過熱）"
             + (f" ＋ 自選清單 {'、'.join(settings.watchlist)}" if settings.watchlist else ""),
             f"- 族群設定（themes.json）：{'、'.join(theme_names) if theme_names else '（未設定）'}",
             "- 自動模式不會跳出下單確認，但風控仍有否決權、每筆交易都記錄理由；全部是模擬交易。"]
    if state.get("last_report"):
        lines.append(f"- 最近的每日報告：`{state['last_report']}`")
    if entries:
        from agents.autopilot import RoundResult

        lines += ["", "#### 最近幾輪"]
        lines += [RoundResult(**e).summary_md() for e in entries]
    return "\n".join(lines)


def autopilot_line(state: dict, running: bool) -> str:
    """側邊面板用的一行狀態。"""
    if not running:
        return "⚪ 自動模式：未執行"
    kind = "回放" if state.get("mode") == "replay" else "即時"
    return f"🟢 自動模式（{kind}）：{state.get('status', '執行中')}"
