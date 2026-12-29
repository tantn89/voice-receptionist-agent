"""What a call achieved, written once when it ends: to SQLite, and to an optional webhook (the "CRM")."""

from __future__ import annotations

import datetime as dt
import json
import logging
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

# Worst case 3 attempts x 2 s + 1.5 s of backoff = 7.5 s, inside LiveKit's 10-second shutdown budget.
WEBHOOK_TIMEOUT_SECONDS = 2.0

INTENTS = ("book", "reschedule", "cancel", "question", "message", "transfer", "other")
OUTCOMES = ("booked", "rescheduled", "cancelled", "answered", "message_taken", "transferred", "abandoned", "failed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS call_record (
    call_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    caller_number TEXT,
    caller_name TEXT,
    intents TEXT NOT NULL,
    outcome TEXT NOT NULL,
    appointment_ids TEXT NOT NULL,
    message TEXT,
    summary TEXT,
    tool_errors INTEGER NOT NULL,
    turns INTEGER NOT NULL
);
"""


@dataclass
class CallRecord:
    call_id: str
    started_at: dt.datetime
    caller_number: str | None = None
    caller_name: str | None = None
    intents: list[str] = field(default_factory=list)
    outcome: str = "abandoned"
    appointment_ids: list[int] = field(default_factory=list)
    message: str | None = None
    summary: str | None = None
    tool_errors: int = 0
    turns: int = 0
    ended_at: dt.datetime | None = None

    def note_intent(self, intent: str) -> None:
        if intent not in INTENTS:
            raise ValueError(f"unknown intent {intent!r}")
        if intent not in self.intents:
            self.intents.append(intent)

    def set_outcome(self, outcome: str) -> None:
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}")
        self.outcome = outcome

    def as_json(self) -> dict[str, object]:
        data = asdict(self)
        data["started_at"] = self.started_at.isoformat()
        data["ended_at"] = self.ended_at.isoformat() if self.ended_at else None
        return data


class CallRecordStore:
    def __init__(self, path: Path, webhook_url: str | None = None, webhook_token: str | None = None) -> None:
        self.path = path
        self.webhook_url = webhook_url
        self.webhook_token = webhook_token
        with closing(sqlite3.connect(path)) as connection:
            connection.executescript(SCHEMA)

    def save(self, record: CallRecord, ended_at: dt.datetime) -> None:
        record.ended_at = ended_at
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO call_record VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (record.call_id, record.started_at.isoformat(), ended_at.isoformat(), record.caller_number,
                 record.caller_name, json.dumps(record.intents), record.outcome, json.dumps(record.appointment_ids),
                 record.message, record.summary, record.tool_errors, record.turns))

    def load(self, call_id: str) -> dict[str, object] | None:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute("SELECT * FROM call_record WHERE call_id = ?", (call_id,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["intents"] = json.loads(data["intents"])
        data["appointment_ids"] = json.loads(data["appointment_ids"])
        return data

    def post_webhook(self, record: CallRecord, attempts: int = 3, client: httpx.Client | None = None) -> bool:
        """Send the record to the webhook; retried with backoff. A failure is logged, never raised:
        the SQLite row is the record of truth and the call has already ended."""
        if not self.webhook_url:
            return False
        headers = {"Authorization": f"Bearer {self.webhook_token}"} if self.webhook_token else {}
        owned = client is None
        client = client or httpx.Client(timeout=WEBHOOK_TIMEOUT_SECONDS)
        try:
            for attempt in range(1, attempts + 1):
                try:
                    response = client.post(self.webhook_url, json=record.as_json(), headers=headers)
                    if response.status_code < 300:
                        return True
                    log.warning("webhook answered %s for call %s (attempt %d)", response.status_code, record.call_id, attempt)
                except httpx.HTTPError as error:
                    log.warning("webhook failed for call %s (attempt %d): %s", record.call_id, attempt, error)
                if attempt < attempts:
                    time.sleep(0.5 * 2 ** (attempt - 1))
            return False
        finally:
            if owned:
                client.close()
