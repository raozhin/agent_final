"""Chainlit 入口：台股模擬操盤系統。

啟動：
    chainlit run app.py

介面功能：
- 多輪對話：訊息交給協調者 Agent（保留對話上下文），回覆逐字串流
- 思考過程：協調者呼叫的每個工具、交易流程每個階段與各 Agent 的輸出，都以可展開的 Step 即時顯示
- 下單確認：風控核准後跳出「確認下單／取消」按鈕（可在設定關閉，改為自動模式）
- 模式切換：左下角「⚙️ 設定」一鍵切換 live／replay
- 持倉與損益面板：右側面板，交易後自動更新；也可用按鈕手動查看
- 手動觸發分析：按鈕輸入股票代號，直接執行交易流程（不經協調者對話，省 token）
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# chainlit run 不會把專案資料夾加入模組搜尋路徑，手動加入
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainlit as cl  # noqa: E402
from chainlit.input_widget import Select, Switch  # noqa: E402

import config  # noqa: E402
from agents.llm import LLMConfigError, describe_model  # noqa: E402
from ui.bridge import StepEmitter, ask_confirmation  # noqa: E402
from ui.formatting import (  # noqa: E402
    MODE_LABELS,
    account_panel_md,
    market_status_md,
    orders_md,
    autopilot_line,
    autopilot_md,
    budget_md,
    cost_footer,
    positions_risk_md,
    replay_status_md,
    usage_detail_md,
    welcome_md,
)
from agents.usage import BudgetExceededError, budget_message, get_ledger  # noqa: E402

logger = logging.getLogger(__name__)

TOOL_LABELS = {
    "TechnicalAnalysis": "📈 詢問技術分析 Agent",
    "NewsSentiment": "📰 詢問新聞情緒 Agent",
    "get_account_overview": "💰 查詢帳戶",
    "check_positions": "🩺 巡檢持股",
    "run_trading_workflow": "⚙️ 執行交易流程",
    "load_skill": "📘 載入技能",
    "read_skill_resource": "📘 讀取技能參考檔",
}

def main_actions() -> list[cl.Action]:
    """主要按鈕（每則訊息都要新建，Action 的 id 不能重複使用）。"""
    actions = [
        cl.Action(name="run_analysis", payload={}, label="🔎 手動分析一檔股票"),
        cl.Action(name="show_account", payload={}, label="📊 持倉與損益"),
        cl.Action(name="check_positions", payload={}, label="🩺 巡檢持股"),
        cl.Action(name="show_usage", payload={}, label="💲 用量明細"),
        cl.Action(name="autopilot", payload={}, label="🤖 自動模式"),
    ]
    if config.settings.mode == "replay":
        actions += [
            cl.Action(name="replay_next", payload={}, label="⏭️ 下一個交易日"),
            cl.Action(name="replay_set_date", payload={}, label="📅 設定回放日"),
        ]
    return actions


def _replay_md() -> str | None:
    """回放模式時回傳回放狀態說明；即時模式回傳 None。"""
    if config.settings.mode != "replay":
        return None
    from mcp_servers.twstock_data.replay import ReplayDataError, default_data

    try:
        return replay_status_md(default_data().status())
    except ReplayDataError as exc:
        return replay_status_md(None, str(exc))


@asynccontextmanager
async def ui_task():
    """按鈕觸發的長時間工作：明確標示任務開始與結束。

    Chainlit 的按鈕回呼不會自動標示任務；但其中的詢問框（AskUserMessage／AskActionMessage）
    結束時會送出 task_start，若沒有對應的 task_end，介面會一直停在「執行中」（設定與按鈕被鎖住）。
    """
    await cl.context.emitter.task_start()
    try:
        yield
    finally:
        await cl.context.emitter.task_end()


# ---------------------------------------------------------------------------
# Session 物件
# ---------------------------------------------------------------------------

class SessionEmitter:
    """交易流程的 emit：每次流程開始時換一個新的 StepEmitter。"""

    def __init__(self):
        self.current = StepEmitter()

    async def __call__(self, stage: str, who: str, data: dict) -> None:
        if stage == "stage" and self.current.stages and self.current.stage_step is None:
            self.current = StepEmitter()   # 上一次流程已結束，開新的
        await self.current(stage, who, data)


async def _confirm(proposal: dict) -> bool:
    return await ask_confirmation(proposal)


def _build_services():
    """建立模擬帳戶、行情服務、交易流程與協調者（依目前的模式）。"""
    from agents.orchestrator import ChatOrchestrator
    from agents.workflow import TradingWorkflow
    from mcp_servers.paper_account.server import PaperAccountService
    from mcp_servers.twstock_data.server import TwStockService

    account = PaperAccountService.default()
    workflow = TradingWorkflow(account, require_confirmation=cl.user_session.get("require_confirmation"))
    emitter = SessionEmitter()
    chat = ChatOrchestrator(workflow=workflow, emit=emitter, confirm=_confirm)
    cl.user_session.set("account", account)
    cl.user_session.set("market", TwStockService.default())
    cl.user_session.set("workflow", workflow)
    cl.user_session.set("emitter", emitter)
    cl.user_session.set("chat", chat)


async def _close_services() -> None:
    chat = cl.user_session.get("chat")
    if chat is not None:
        await chat.close()
        cl.user_session.set("chat", None)


async def _market_status() -> dict | None:
    market = cl.user_session.get("market")
    if market is None:
        return None
    try:
        return await market.market_status()
    except Exception as exc:  # 市場狀態查不到不影響使用
        logger.warning("市場狀態查詢失敗：%s", exc)
        return None


async def _refresh_panel() -> None:
    """更新右側「持倉與損益」面板。"""
    account = cl.user_session.get("account")
    if account is None:
        return
    acct = await account.get_account()
    history = await account.get_order_history(limit=10)
    content = (account_panel_md(acct) + "\n\n" + orders_md(history.get("orders") or [])
               + "\n\n### 模型預算\n" + budget_md(get_ledger().summary())
               + "\n\n" + autopilot_line(_pilot_store().state(), _pilot_store().is_running()))
    title = "持倉與損益"
    if config.settings.mode == "replay":
        replay_date = getattr(account.prices, "replay_date", None)
        try:
            title += f"（回放 {replay_date()}）" if replay_date else ""
        except Exception:
            pass
    await cl.ElementSidebar.set_title(title)
    await cl.ElementSidebar.set_elements([cl.Text(name="帳戶", content=content)])


# ---------------------------------------------------------------------------
# 對話開始／設定
# ---------------------------------------------------------------------------

@cl.set_starters
async def starters():
    return [
        cl.Starter(label="2330 技術面如何？", message="2330 台積電的技術面如何？請簡短回答"),
        cl.Starter(label="幫我操作 2884", message="幫我看 2884 玉山金要不要買，執行完整交易流程"),
        cl.Starter(label="查詢帳戶", message="我的模擬帳戶現在的現金與持股？"),
        cl.Starter(label="交易策略是什麼？", message="這個系統的交易策略規則是什麼？"),
    ]


@cl.on_chat_start
async def on_chat_start():
    s = config.settings
    cl.user_session.set("require_confirmation", s.require_order_confirmation)
    await cl.ChatSettings([
        Select(id="mode", label="模式", values=["live", "replay"], initial_value=s.mode,
               description="live：即時報價（mis.twse）；replay：歷史回放"),
        Switch(id="require_confirmation", label="下單前人工確認", initial=s.require_order_confirmation,
               description="關閉後為自動模式：風控核准即模擬下單"),
    ]).send()

    try:
        _build_services()
    except LLMConfigError as exc:
        await cl.ErrorMessage(content=f"模型設定有誤：{exc}\n請檢查 .env 後重新整理頁面。").send()
        return
    status = await _market_status()
    await cl.Message(
        content=welcome_md(s.mode, describe_model("orchestrator"), s.require_order_confirmation, status,
                           _replay_md()) + "\n\n" + budget_md(get_ledger().summary()),
        actions=main_actions(),
    ).send()
    await _refresh_panel()


@cl.on_settings_update
async def on_settings_update(new: dict):
    notes = []
    require = bool(new.get("require_confirmation", True))
    if require != cl.user_session.get("require_confirmation"):
        cl.user_session.set("require_confirmation", require)
        workflow = cl.user_session.get("workflow")
        if workflow is not None:
            workflow.require_confirmation = require
        notes.append(f"下單前人工確認：{'開啟' if require else '關閉（自動模式）'}")

    mode = new.get("mode", config.settings.mode)
    if mode != config.settings.mode:
        config.set_mode(mode)
        await _close_services()       # MCP 子行程要用新模式重新啟動
        _build_services()
        notes.append(f"已切換為{MODE_LABELS[mode]}（{'回放帳戶' if mode == 'replay' else '即時帳戶'}）")
        notes.append(market_status_md(await _market_status(), mode))
        if _replay_md():
            notes.append(_replay_md())
    if notes:
        await cl.Message(content="\n\n".join(notes), actions=main_actions()).send()
        await _refresh_panel()


@cl.on_chat_end
async def on_chat_end():
    await _close_services()


# ---------------------------------------------------------------------------
# 多輪對話
# ---------------------------------------------------------------------------

@cl.on_message
async def on_message(message: cl.Message):
    chat = cl.user_session.get("chat")
    if chat is None:
        await cl.ErrorMessage(content="系統尚未就緒，請檢查模型設定後重新整理頁面。").send()
        return

    ledger = get_ledger()
    if ledger.exceeded():
        await cl.ErrorMessage(content=budget_message(ledger)).send()
        return
    cost_before = ledger.total_cost()

    reply = cl.Message(content="")
    tool_steps: dict[str, cl.Step] = {}
    called: set[str] = set()
    try:
        stream = chat.run(message.content, stream=True)
        async for update in stream:
            for c in update.contents:
                if c.type == "function_call" and c.name and c.call_id not in tool_steps:
                    # 協調者呼叫的工具：顯示成 Step（交易流程會在其中展開各階段）
                    step = cl.Step(name=TOOL_LABELS.get(c.name, c.name), type="tool", show_input=False)
                    await step.send()
                    tool_steps[c.call_id] = step
                    called.add(c.name)
                elif c.type == "function_result" and c.call_id in tool_steps:
                    step = tool_steps[c.call_id]
                    step.output = str(c.result)[:3000]
                    await step.update()
            if update.text:
                await reply.stream_token(update.text)
        await stream.get_final_response()
    except BudgetExceededError as exc:
        await cl.ErrorMessage(content=str(exc)).send()
        return
    except Exception as exc:
        logger.exception("對話失敗")
        await cl.ErrorMessage(content=f"處理失敗：{type(exc).__name__}: {exc}\n"
                                      "若是即時報價問題，可在設定切換為 replay 模式。").send()
        return
    await reply.stream_token("\n\n---\n" + cost_footer(ledger.total_cost() - cost_before, ledger.summary()))
    await reply.send()
    if called & {"run_trading_workflow", "get_account_overview", "check_positions"}:
        await _refresh_panel()


# ---------------------------------------------------------------------------
# 按鈕
# ---------------------------------------------------------------------------

@cl.action_callback("run_analysis")
async def on_run_analysis(action: cl.Action):
    """手動觸發分析：直接跑交易流程，不經過協調者對話（省 token）。"""
    workflow = cl.user_session.get("workflow")
    if workflow is None:
        await cl.ErrorMessage(content="系統尚未就緒。").send()
        return
    ledger = get_ledger()
    if ledger.exceeded():
        await cl.ErrorMessage(content=budget_message(ledger)).send()
        return
    async with ui_task():
        res = await cl.AskUserMessage(content="請輸入要分析的股票代號（例如 2330）：", timeout=120).send()
        symbol = (res or {}).get("output", "").strip()
        if not symbol:
            return
        emitter = StepEmitter()
        try:
            report = await workflow.run(symbol, emit=emitter, confirm=_confirm)
        except ValueError as exc:   # 代號格式錯誤
            await cl.ErrorMessage(content=f"無法分析：{exc}").send()
            return
        await cl.Message(content=report.summary_markdown() + "\n\n---\n" + budget_md(ledger.summary()),
                         actions=main_actions()).send()
        await _refresh_panel()


@cl.action_callback("show_account")
async def on_show_account(action: cl.Action):
    account = cl.user_session.get("account")
    if account is None:
        return
    acct = await account.get_account()
    history = await account.get_order_history(limit=10)
    await cl.Message(content=account_panel_md(acct) + "\n\n" + orders_md(history.get("orders") or [])).send()
    await _refresh_panel()


@cl.action_callback("check_positions")
async def on_check_positions(action: cl.Action):
    account = cl.user_session.get("account")
    if account is None:
        return
    await cl.Message(content=positions_risk_md(await account.check_positions_risk())).send()


# ---------------------------------------------------------------------------
# 歷史回放
# ---------------------------------------------------------------------------

async def _after_replay_move(new_date) -> None:
    """回放日變更後：重建服務（新聞 Agent 要知道新的日期）、顯示持股巡檢、更新面板。"""
    await _close_services()
    _build_services()
    account = cl.user_session.get("account")
    check = await account.check_positions_risk()
    await cl.Message(content=f"{_replay_md()}\n\n{positions_risk_md(check)}", actions=main_actions()).send()
    await _refresh_panel()


@cl.action_callback("replay_next")
async def on_replay_next(action: cl.Action):
    from mcp_servers.twstock_data.replay import ReplayDataError, default_data

    try:
        new_date = default_data().advance(1)
    except ReplayDataError as exc:
        await cl.ErrorMessage(content=str(exc)).send()
        return
    await _after_replay_move(new_date)


@cl.action_callback("replay_set_date")
async def on_replay_set_date(action: cl.Action):
    from datetime import date

    from mcp_servers.twstock_data.replay import ReplayDataError, default_data

    async with ui_task():
        res = await cl.AskUserMessage(content="請輸入回放日期（例如 2026-11-20）：", timeout=120).send()
        text = (res or {}).get("output", "").strip()
        if not text:
            return
        try:
            new_date = default_data().set_date(date.fromisoformat(text))
        except (ValueError, ReplayDataError) as exc:
            await cl.ErrorMessage(content=f"無法設定回放日：{exc}").send()
            return
        await _after_replay_move(new_date)


@cl.action_callback("show_usage")
async def on_show_usage(action: cl.Action):
    await cl.Message(content=usage_detail_md(get_ledger().summary())).send()


# ---------------------------------------------------------------------------
# 自動模式（獨立子行程；這裡只負責開始／停止、設定偏好、顯示紀錄）
# ---------------------------------------------------------------------------

def _pilot_store():
    from agents.autopilot import AutopilotStore

    return AutopilotStore.default()


def _autopilot_actions(running: bool) -> list[cl.Action]:
    actions = [cl.Action(name="autopilot_prefs", payload={}, label="✏️ 設定投資偏好")]
    if running:
        actions.append(cl.Action(name="autopilot_stop", payload={}, label="⏹️ 停止自動模式"))
    elif config.settings.mode == "live":
        actions.append(cl.Action(name="autopilot_start", payload={"kind": "live"}, label="▶️ 開始即時自動模式"))
    else:
        actions.append(cl.Action(name="autopilot_start", payload={"kind": "replay"}, label="▶️ 自動回放 N 個交易日"))
    actions.append(cl.Action(name="autopilot_summary", payload={}, label="📈 試跑成績"))
    actions.append(cl.Action(name="autopilot", payload={}, label="🔄 重新整理狀態"))
    return actions


async def _show_autopilot(prefix: str = "") -> None:
    store = _pilot_store()
    running = store.is_running()
    from tools.themes import load_themes

    content = autopilot_md(store.state(), running, store.preferences(), store.log_entries(limit=3),
                           config.settings, list(load_themes(config.THEMES_PATH)))
    await cl.Message(content=(prefix + "\n\n" if prefix else "") + content,
                     actions=_autopilot_actions(running)).send()
    await _refresh_panel()


@cl.action_callback("autopilot")
async def on_autopilot(action: cl.Action):
    await _show_autopilot()


@cl.action_callback("autopilot_prefs")
async def on_autopilot_prefs(action: cl.Action):
    store = _pilot_store()
    async with ui_task():
        res = await cl.AskUserMessage(
            content="請用一段話描述你的投資偏好（例如「偏好記憶體和被動元件，保守一點，不要碰航運」）。"
                    "提到 themes.json 裡的族群名稱時，該族群會被列入候選或排除。"
                    f"\n目前：{store.preferences() or '（未設定）'}", timeout=300).send()
        text = (res or {}).get("output", "").strip()
        if not text:
            return
        store.set_preferences(text)
    await _show_autopilot("✅ 已更新投資偏好，下一輪開始生效。偏好只會讓決策更保守，不能放寬風控規則。")


@cl.action_callback("autopilot_start")
async def on_autopilot_start(action: cl.Action):
    from agents.autopilot import start_background

    ledger = get_ledger()
    if ledger.exceeded():
        await cl.ErrorMessage(content=budget_message(ledger)).send()
        return
    kind = action.payload.get("kind", "live")
    async with ui_task():
        if kind == "replay":
            res = await cl.AskUserMessage(content="要自動回放幾個交易日？（1～60，預設 20；本次花費上限 $5）",
                                          timeout=120).send()
            text = (res or {}).get("output", "").strip() or "20"
            if not text.isdigit() or not 1 <= int(text) <= 60:
                await cl.ErrorMessage(content="請輸入 1～60 的整數").send()
                return
            args = ["replay", "--days", text]
        else:
            args = ["run"]
        try:
            pid = start_background(args, config.settings.mode)
        except RuntimeError as exc:
            await cl.ErrorMessage(content=str(exc)).send()
            return
    await _show_autopilot(f"▶️ 自動模式已在背景啟動（程式編號 {pid}）。關掉瀏覽器也會繼續執行；"
                          "按「重新整理狀態」查看最新進度。")


@cl.action_callback("autopilot_summary")
async def on_autopilot_summary(action: cl.Action):
    """試跑成績：數字全部由 tools/performance.py 計算，不經過模型（不花錢）。"""
    from agents.autopilot import compute_performance
    from tools.performance import summary_md

    try:
        account, market = cl.user_session.get("account"), cl.user_session.get("market")
        s = await compute_performance(account, _pilot_store(), config.settings.mode, market.history)
        content = summary_md(s, config.settings.mode)
        if not s["days"]:
            content += "\n\n（還沒有權益紀錄：自動模式每天收盤後寫每日報告時會記一筆。）"
    except Exception as exc:
        content = f"❌ 無法計算試跑成績：{exc}"
    await cl.Message(content=content, actions=_autopilot_actions(_pilot_store().is_running())).send()


@cl.action_callback("autopilot_stop")
async def on_autopilot_stop(action: cl.Action):
    _pilot_store().request_stop()
    await _show_autopilot("⏹️ 已送出停止指令，約 30 秒內停止（正在分析的那一檔會先做完）。")
