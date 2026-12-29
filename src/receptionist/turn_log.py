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
_DIGITS = re.compile(r"\+?\d[\d\s().,-]{5,}\d")  # commas too: transcripts read numbers back as "555, 010, ..."
# Dates, times and ISO timestamps are shielded before masking, so "2027-01-05 555 010 1234" keeps
# its date and loses the number.
_DATE_OR_TIME = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:[+-]\d{2}:\d{2}|Z)?)?|\b\d{1,2}:\d{2}\b")
PHONE_KEYS = frozenset({"phone", "caller", "caller_number", "number"})
MIN_PHONE_DIGITS = 7  # the tools accept 7-digit local numbers


def _last_three(text: str) -> str:
    digits = re.sub(r"\D", "", text)
    return "***" + digits[-3:] if digits else text


_WORD_DIGITS = {"zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_DIGIT_WORD = r"(?:zero|oh|o|one|two|three|four|five|six|seven|eight|nine|\d)"
# A number read aloud: "one two one three six one eight ..." (speech-to-text often writes digits as words).
_SPOKEN_NUMBER = re.compile(rf"\b{_DIGIT_WORD}(?:[\s,.-]+{_DIGIT_WORD}){{6,}}\b", re.IGNORECASE)


def _mask_spoken(match: re.Match[str]) -> str:
    digits = "".join(_WORD_DIGITS.get(w.lower(), w) for w in re.findall(r"[A-Za-z]+|\d", match.group()))
    return "***" + digits[-3:]


def mask_phone(text: str) -> str:
    """Keep only the last 3 digits of anything that looks like a phone number, written or read aloud."""
    text = _SPOKEN_NUMBER.sub(_mask_spoken, text)
    shielded: list[str] = []

    def _shield(match: re.Match[str]) -> str:
        shielded.append(match.group())
        return f"\x00{len(shielded) - 1}\x00"

    def _mask(match: re.Match[str]) -> str:
        found = match.group()
        return _last_three(found) if len(re.sub(r"\D", "", found)) >= MIN_PHONE_DIGITS else found

    masked = _DIGITS.sub(_mask, _DATE_OR_TIME.sub(_shield, text))
    return re.sub(r"\x00(\d+)\x00", lambda m: shielded[int(m.group(1))], masked)


def scrub(value: Any, key: str | None = None) -> Any:
    """Mask phone numbers anywhere in a log value: nested dicts and lists, and whole values under phone keys."""
    if isinstance(value, dict):
        return {k: scrub(v, k) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [scrub(v, key) for v in value]
    if isinstance(value, str):
        return _last_three(value) if key in PHONE_KEYS and value != "unknown" else mask_phone(value)
    return value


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
        row.update(scrub(fields))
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
