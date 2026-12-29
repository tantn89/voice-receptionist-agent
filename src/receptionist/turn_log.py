"""One JSON line per call event, so a broken call can be replayed as a timeline.

Events carry the call id, a monotonic offset from the call start in milliseconds, and a kind.
Phone numbers are masked before they are written.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

KINDS = (
    "call_start", "call_end",
    "user_speech",            # final transcript of a caller turn
    "eou",                    # end of the caller's turn detected
    "llm_start", "llm_first_token", "llm_end",
    "tool_call", "tool_result",
    "tts_first_audio",
    "agent_speech",           # what the agent said
    "interruption",           # the caller spoke over the agent
    "metrics",                # per-stage latency as reported by the voice pipeline
    "fault",                  # a planted fault fired (demo only)
    "error",
)
_DIGITS = re.compile(r"\+?\d[\d\s().-]{6,}\d")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def mask_phone(text: str) -> str:
    """Keep only the last 3 digits of anything that looks like a phone number."""
    def _mask(match: re.Match[str]) -> str:
        found = match.group()
        digits = re.sub(r"\D", "", found)
        if len(digits) < 9 or _DATE.match(found):  # dates and short numbers are not phone numbers
            return found
        return "***" + digits[-3:]
    return _DIGITS.sub(_mask, text)


class TurnLog:
    def __init__(self, path: Path, call_id: str) -> None:
        self.path = path
        self.call_id = call_id
        self._start = time.monotonic()
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **fields: Any) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        row = {"call_id": self.call_id, "t_ms": round((time.monotonic() - self._start) * 1000),
               "at": dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds"), "kind": kind}
        for key, value in fields.items():
            row[key] = mask_phone(value) if isinstance(value, str) else value
        line = json.dumps(row, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def read_call(path: Path, call_id: str) -> list[dict[str, Any]]:
    """All events of one call from a log file, in time order."""
    events = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("call_id") == call_id:
                    events.append(row)
    return sorted(events, key=lambda e: e["t_ms"])
