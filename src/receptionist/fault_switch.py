"""Planted faults for the debugging demo, off unless named in RECEPTIONIST_FAULTS.

- tool_timeout: the calendar tools stall past the tool timeout.
- misheard_date: speech-to-text turns "fifteenth" into "fifth" (and 15th into 5th), as a noisy line might.
- webhook_down: the CRM webhook answers 503 every time.

Each fault writes a "fault" event to the turn log when it fires, so the debug page can show how a
real failure of that kind looks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

KNOWN = ("tool_timeout", "misheard_date", "webhook_down")
CALENDAR_TOOLS = ("check_availability", "book_appointment", "reschedule_appointment", "cancel_appointment")
_MISHEARD = [(re.compile(r"\bfifteenth\b", re.IGNORECASE), "fifth"), (re.compile(r"\b15th\b", re.IGNORECASE), "5th")]


@dataclass(frozen=True)
class FaultSwitch:
    enabled: frozenset[str] = field(default_factory=frozenset)
    stall_seconds: float = 30.0

    @classmethod
    def from_text(cls, text: str | None) -> FaultSwitch:
        names = frozenset(n.strip() for n in (text or "").split(",") if n.strip())
        unknown = names - set(KNOWN)
        if unknown:
            raise ValueError(f"unknown faults {sorted(unknown)}; known: {', '.join(KNOWN)}")
        return cls(names)

    def tool_delay(self, tool: str) -> float:
        return self.stall_seconds if "tool_timeout" in self.enabled and tool in CALENDAR_TOOLS else 0.0

    def mishear(self, transcript: str) -> str:
        if "misheard_date" not in self.enabled:
            return transcript
        for pattern, replacement in _MISHEARD:
            transcript = pattern.sub(replacement, transcript)
        return transcript

    @property
    def webhook_down(self) -> bool:
        return "webhook_down" in self.enabled
