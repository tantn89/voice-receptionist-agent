"""A stand-in LLM that plays a fixed script, for offline tests and the offline demo.

Each call to the model takes the next step of the script: some text to say, tool calls to make,
or both. It records what it was shown (the caller's words or a tool's output), so a test can
check that the tool results reached the model. It decides nothing; it lets the real agent, tools,
calendar and logs run end to end without an API key. Whether a real model picks the right tool
is checked by the live scenario runs instead.

Written after the pattern of LiveKit's own tests/fake_llm.py (Apache-2.0).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from livekit.agents.llm import LLM, ChatChunk, ChatContext, ChoiceDelta, FunctionToolCall, LLMStream, Tool, ToolChoice
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr


@dataclass
class ScriptStep:
    say: str = ""
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


class ScriptExhausted(AssertionError):
    pass


class ScriptedLLM(LLM):
    def __init__(self, steps: list[ScriptStep], think_seconds: float = 0.0) -> None:
        """think_seconds delays each reply, to stand in for a real model's time to first token."""
        super().__init__()
        self.think_seconds = think_seconds
        self.steps = list(steps)
        self.position = 0
        self.seen: list[str] = []

    @property
    def model(self) -> str:
        return "scripted"

    def chat(self, *, chat_ctx: ChatContext, tools: list[Tool] | None = None,
             conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
             parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN, tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
             extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN) -> LLMStream:
        last = chat_ctx.items[-1] if chat_ctx.items else None
        if last is not None and last.type == "function_call_output":
            self.seen.append(last.output)
        elif last is not None and last.type == "message":
            self.seen.append(last.text_content or "")
        if self.position >= len(self.steps):
            raise ScriptExhausted(f"the script has {len(self.steps)} steps; the model was asked again after: {self.seen[-1:]}")
        step = self.steps[self.position]
        self.position += 1
        return _ScriptedStream(self, step, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)


class _ScriptedStream(LLMStream):
    def __init__(self, llm: ScriptedLLM, step: ScriptStep, *, chat_ctx: ChatContext, tools: list[Tool],
                 conn_options: APIConnectOptions) -> None:
        super().__init__(llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._step = step
        self._llm = llm
        self._llm_position = llm.position

    async def _run(self) -> None:
        if self._llm.think_seconds:
            await asyncio.sleep(self._llm.think_seconds)
        calls = [FunctionToolCall(name=name, arguments=json.dumps(args), call_id=f"call_{self._llm_position}_{i}")
                 for i, (name, args) in enumerate(self._step.calls)]
        self._event_ch.send_nowait(ChatChunk(id=f"step-{self._llm_position}",
                                             delta=ChoiceDelta(role="assistant", content=self._step.say or None,
                                                               tool_calls=calls)))
