"""Turn the voice session's events into turn-log lines: transcripts, latency per stage, errors.

Latency comes from the metrics LiveKit attaches to each chat message:
- caller turns: transcription_delay (end of speech to final transcript) and end_of_turn_delay;
- agent turns: llm_node_ttft (model's first token), tts_node_ttfb (first audio) and e2e_latency
  (end of the caller's speech to the agent's first audio).
"""

from __future__ import annotations

from typing import Any

from livekit.agents import AgentSession

from receptionist.call_record import CallRecord
from receptionist.turn_log import TurnLog

USER_METRICS = ("transcription_delay", "end_of_turn_delay", "on_user_turn_completed_delay")
AGENT_METRICS = ("llm_node_ttft", "tts_node_ttfb", "e2e_latency")


def _seconds_to_ms(metrics: dict[str, Any], names: tuple[str, ...]) -> dict[str, int]:
    return {f"{name}_ms": round(metrics[name] * 1000) for name in names if isinstance(metrics.get(name), int | float)}


def attach_session_logging(session: AgentSession, log: TurnLog, record: CallRecord) -> None:
    @session.on("conversation_item_added")
    def _on_item(event: Any) -> None:
        item = event.item
        if getattr(item, "type", None) != "message":
            return
        metrics = dict(item.metrics or {})
        text = item.text_content or ""
        if item.role == "user":
            record.turns += 1
            log.event("user_speech", text=text, confidence=item.transcript_confidence)
            stages = _seconds_to_ms(metrics, USER_METRICS)
        elif item.role == "assistant":
            log.event("agent_speech", text=text, interrupted=bool(item.interrupted))
            if item.interrupted:
                log.event("interruption", text=text)
            stages = _seconds_to_ms(metrics, AGENT_METRICS)
        else:
            return
        if stages:
            log.event("metrics", role=item.role, **stages)

    @session.on("error")
    def _on_error(event: Any) -> None:
        error = getattr(event, "error", None)
        log.event("error", source=type(getattr(event, "source", None)).__name__, error=f"{type(error).__name__}: {error}",
                  recoverable=bool(getattr(error, "recoverable", False)))

    @session.on("close")
    def _on_close(event: Any) -> None:
        reason = getattr(event.reason, "value", str(event.reason))
        log.event("call_end", reason=reason, error=str(event.error) if event.error else None)
