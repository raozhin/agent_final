"""測試用的假 LLM：照劇本回覆，不實際呼叫任何 API（CLAUDE.md：單元測試一律 mock LLM）。

組合方式與 OpenAIChatClient 相同（FunctionInvocationLayer + BaseChatClient），
所以 Agent 的工具呼叫迴圈、回合數上限、token 用量加總都會照真實流程運作。
"""

from __future__ import annotations

from agent_framework import (
    BaseChatClient,
    ChatMiddlewareLayer,
    ChatResponse,
    ChatResponseUpdate,
    Content,
    FunctionInvocationLayer,
    Message,
)


def tool_call(name: str, call_id: str = "call_1", **arguments) -> ChatResponse:
    """劇本的一步：模型要求呼叫工具。"""
    return ChatResponse(
        messages=[Message("assistant", [Content.from_function_call(call_id, name, arguments=arguments)])],
        usage_details={"input_token_count": 100, "output_token_count": 20, "total_token_count": 120},
    )


def reply(text: str) -> ChatResponse:
    """劇本的一步：模型回覆文字。"""
    return ChatResponse(
        messages=[Message("assistant", [text])],
        usage_details={"input_token_count": 200, "output_token_count": 50, "total_token_count": 250},
    )


class ScriptedChatClient(FunctionInvocationLayer, ChatMiddlewareLayer, BaseChatClient):
    """依序回傳劇本中的 ChatResponse；requests 記錄每次收到的訊息，方便檢查。

    劇本中的某一步也可以是函數 f(messages) -> ChatResponse，在執行當下才產生回覆
    （例如要引用程式剛發出的核准單號）。
    """

    def __init__(self, script: list, **kwargs):
        super().__init__(**kwargs)
        self.script = list(script)
        self.requests: list[list[Message]] = []

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        self.requests.append(list(messages))
        if not self.script:
            raise AssertionError("假 LLM 的劇本已經用完，Agent 呼叫次數超出預期")
        step = self.script.pop(0)
        if callable(step):
            step = step(messages)
        if stream:
            async def _gen():
                for m in step.messages:
                    yield ChatResponseUpdate(role="assistant", contents=m.contents)
                if step.usage_details:
                    yield ChatResponseUpdate(role="assistant", contents=[Content.from_usage(step.usage_details)])

            return self._build_response_stream(_gen())

        async def _get():
            return step

        return _get()
