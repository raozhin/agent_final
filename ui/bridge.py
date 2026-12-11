"""把交易流程的 emit／confirm 回呼接到 Chainlit。

- StepEmitter：每個流程階段是一個 Step，各 Agent 是其下的子 Step，Agent 的輸出逐字串流進去
  （技術分析與新聞情緒平行執行時，兩個子 Step 會同時更新）
- ask_confirmation：顯示「確認下單／取消」按鈕，逾時視為取消

Step 的建立方式可注入（step_factory），單元測試不需要啟動 Chainlit。
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from ui.formatting import proposal_md

AGENT_LABELS = {
    "TechnicalAnalyst": "📈 技術分析 Agent",
    "NewsSentimentAnalyst": "📰 新聞情緒 Agent",
    "Orchestrator": "🧭 協調者",
    "RiskManager": "🛡️ 風控 Agent",
    "TradeExecutor": "💼 交易執行 Agent",
}


def agent_label(name: str) -> str:
    return AGENT_LABELS.get(name, name)


def _default_step_factory(**kwargs):
    import chainlit as cl

    return cl.Step(**kwargs)


class StepEmitter:
    """把 workflow 的 emit(stage, who, data) 轉成 Chainlit Step。"""

    def __init__(self, step_factory: Callable[..., Any] | None = None):
        self.step_factory = step_factory or _default_step_factory
        self.stage_step = None
        self.agent_steps: dict[str, Any] = {}
        self.stages: list[str] = []

    async def _close_stage(self) -> None:
        for step in self.agent_steps.values():
            await step.update()
        self.agent_steps.clear()
        if self.stage_step is not None:
            await self.stage_step.update()
            self.stage_step = None

    async def __call__(self, stage: str, who: str, data: dict) -> None:
        if stage == "stage":
            await self._close_stage()
            self.stages.append(who)
            self.stage_step = self.step_factory(name=who, type="run", default_open=True, show_input=False)
            await self.stage_step.send()
            return

        if stage == "done":
            await self._close_stage()
            return

        if stage == "proposal":
            if self.stage_step is not None:
                self.stage_step.output = (f"委託提案：{'買進' if data['side'] == 'buy' else '賣出'} "
                                          f"{data['shares']:,} 股，參考價 {data['price']}（{data.get('size_reason', '')}）")
                await self.stage_step.update()
            return

        step = self.agent_steps.get(who)
        if stage == "agent_start":
            parent = self.stage_step.id if self.stage_step is not None else None
            step = self.step_factory(name=agent_label(who), type="llm", parent_id=parent, show_input=False)
            self.agent_steps[who] = step
            await step.send()
        elif step is None:
            return
        elif stage == "tool_call":
            await step.stream_token(f"\n\n🔧 呼叫工具：`{data['tool']}`\n\n")
        elif stage == "agent_text":
            await step.stream_token(data["text"])
        elif stage == "agent_done":
            if not (step.output or "").strip() and data.get("text"):
                step.output = data["text"]
            await step.update()
        elif stage == "agent_error":
            step.is_error = True
            step.output = (step.output or "") + f"\n\n❌ 執行失敗：{data['error']}"
            await step.update()

    async def close(self) -> None:
        await self._close_stage()


async def ask_confirmation(proposal: dict, timeout: int = 180,
                           ask: Callable[..., Awaitable[dict | None]] | None = None) -> bool:
    """顯示下單確認按鈕；只有按下「確認下單」才回傳 True（逾時或取消都不下單）。"""
    if ask is None:
        import chainlit as cl

        async def ask(content, actions, timeout):
            return await cl.AskActionMessage(content=content, actions=actions, timeout=timeout).send()

        actions = [
            cl.Action(name="confirm_order", payload={"value": "confirm"}, label="✅ 確認下單"),
            cl.Action(name="cancel_order", payload={"value": "cancel"}, label="❌ 取消"),
        ]
    else:
        actions = [{"value": "confirm"}, {"value": "cancel"}]
    res = await ask(proposal_md(proposal), actions, timeout)
    return bool(res) and (res.get("payload") or {}).get("value") == "confirm"
