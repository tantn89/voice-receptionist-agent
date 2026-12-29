"""Read the turn log back: one call as a timeline, and latency per stage over many calls."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from receptionist.turn_log import read_call

STAGES = ("transcription_delay_ms", "end_of_turn_delay_ms", "llm_node_ttft_ms", "tts_node_ttfb_ms", "e2e_latency_ms")


def _describe(event: dict[str, Any]) -> str:
    kind = event["kind"]
    if kind in ("user_speech", "agent_speech"):
        who = "caller" if kind == "user_speech" else "agent "
        cut = " (cut off by the caller)" if event.get("interrupted") else ""
        return f'{who}: "{event.get("text", "")}"{cut}'
    if kind == "tool_call":
        return f"tool   -> {event['tool']}({json.dumps(event.get('args', {}), ensure_ascii=False)})"
    if kind == "tool_result":
        if event.get("ok"):
            return f"tool   <- {event['tool']} ok in {event.get('ms', '?')} ms: {event.get('result', '')}"
        why = event.get("refused") or (f"timed out after {event['timeout_s']} s" if "timeout_s" in event else "failed")
        return f"tool   <- {event['tool']} FAILED: {why}"
    if kind == "metrics":
        stages = ", ".join(f"{k.removesuffix('_ms')} {v} ms" for k, v in event.items() if k.endswith("_ms") and k != "t_ms")
        return f"timing ({event.get('role')}): {stages}"
    if kind == "fault":
        details = {k: v for k, v in event.items() if k not in ("call_id", "t_ms", "at", "kind", "fault")}
        return f"FAULT  {event['fault']} {json.dumps(details, ensure_ascii=False)}"
    if kind == "error":
        return f"ERROR  {event.get('tool') or event.get('source', '')}: {event.get('error')}"
    rest = {k: v for k, v in event.items() if k not in ("call_id", "t_ms", "at", "kind")}
    return f"{kind} {json.dumps(rest, ensure_ascii=False)}" if rest else kind


def timeline(log_path: Path, call_id: str) -> list[str]:
    return [f"{event['t_ms'] / 1000:7.2f}s  {_describe(event)}" for event in read_call(log_path, call_id)]


def call_ids(log_path: Path) -> list[str]:
    seen: dict[str, None] = {}
    with log_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                seen.setdefault(json.loads(line)["call_id"], None)
    return list(seen)


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    return statistics.quantiles(ordered, n=100, method="inclusive")[round(share * 100) - 1]


def latency_summary(log_path: Path) -> dict[str, dict[str, float]]:
    """p50/p95/max per stage over every metrics event in the log."""
    values: dict[str, list[float]] = defaultdict(list)
    with log_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                event = json.loads(line)
                if event["kind"] == "metrics":
                    for stage in STAGES:
                        if isinstance(event.get(stage), int | float):
                            values[stage].append(float(event[stage]))
    return {stage: {"n": len(v), "p50": round(percentile(v, 0.5)), "p95": round(percentile(v, 0.95)), "max": round(max(v))}
            for stage, v in values.items() if v}
