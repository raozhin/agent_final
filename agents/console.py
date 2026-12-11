"""開發用：在終端機串流顯示 Agent 的工具呼叫與回覆（各 Agent 的 python -m 指令共用）。

正式介面是 Chainlit（步驟 9）；這裡只是方便單獨測試每個 Agent。
"""

from __future__ import annotations

from agent_framework import Agent, AgentResponse


async def stream_to_console(agent: Agent, prompt: str) -> AgentResponse:
    """執行 Agent 並即時印出過程，回傳最終回應（含 token 用量）。"""
    stream = agent.run(prompt, stream=True)
    seen_calls: set[str] = set()
    async for update in stream:
        for content in update.contents:
            # 串流時工具參數會分成很多小段傳來，同一個 call_id 只顯示一次工具名稱
            if content.type == "function_call" and content.name and content.call_id not in seen_calls:
                seen_calls.add(content.call_id)
                print(f"\n[呼叫工具] {content.name}", flush=True)
            elif content.type == "function_result":
                print("[工具完成]", flush=True)
        if update.text:
            print(update.text, end="", flush=True)
    final = await stream.get_final_response()
    print(f"\n\n[token 用量] {final.usage_details}", flush=True)
    return final
