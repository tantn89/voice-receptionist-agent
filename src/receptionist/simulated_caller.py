"""A second model plays the caller from a scenario's goal, so live runs are not limited to fixed lines."""

from __future__ import annotations

from livekit.agents import llm

from receptionist.scenario_runner import CallerTurn, Scenario

DONE = "[done]"

CALLER_INSTRUCTIONS = """You are a person phoning a dental clinic. Your goal: {goal}
Speak like a caller on the phone: one short sentence or two, casual, no lists.
Give your name and phone number only when asked or when it is natural.
If the receptionist asks you to confirm details that are right, say yes.
Answer only what the receptionist just said; do not answer questions it has not asked yet.
Say goodbye only after the receptionist has confirmed your goal is done (booked, moved, cancelled,
message taken, question answered), or it clearly cannot be done. Then add {done} at the end."""


async def _complete(model: llm.LLM, chat: llm.ChatContext) -> str:
    text = []
    async with model.chat(chat_ctx=chat) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                text.append(chunk.delta.content)
    return "".join(text).strip()


def model_caller(model: llm.LLM, scenario: Scenario) -> CallerTurn:
    """A caller that answers the transcript so far; returns None once it has said goodbye."""
    finished = False

    async def next_line(transcript: list[tuple[str, str]]) -> str | None:
        nonlocal finished
        if finished:
            return None
        chat = llm.ChatContext.empty()
        chat.add_message(role="system", content=CALLER_INSTRUCTIONS.format(goal=scenario.goal, done=DONE))
        if not transcript:
            chat.add_message(role="user", content="(The receptionist has picked up. Start the call.)")
        for speaker, text in transcript:
            # From the caller model's side, the receptionist is the "user".
            chat.add_message(role="assistant" if speaker == "caller" else "user", content=text or "(silence)")
        line = await _complete(model, chat)
        if DONE in line:
            finished = True
            line = line.replace(DONE, "").strip()
        return line or None

    return next_line
