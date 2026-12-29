"""The clinic's appointment book in SQLite: free slots, booking, moving and cancelling.

Every write runs in its own BEGIN IMMEDIATE transaction and re-checks the slot inside it, so two
calls racing for the same slot cannot both get it. Lock waits and commits respect the tool
call's deadline (see tool_deadline).
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from receptionist.clinic_profile import ClinicProfile
from receptionist.tool_deadline import DeadlineExceeded, checkpoint, lock_wait_seconds

SCHEMA = """
CREATE TABLE IF NOT EXISTS appointment (
    appointment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    service TEXT NOT NULL,
    starts_at TEXT NOT NULL,
    ends_at TEXT NOT NULL,
    patient_name TEXT NOT NULL,
    phone TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('booked', 'cancelled')),
    call_id TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS appointment_by_start ON appointment (status, starts_at);
"""
MIN_LEAD = dt.timedelta(hours=1)  # no booking that starts within the hour


class BookingError(Exception):
    """A booking request the calendar refused; the message is safe to read to the caller."""


@dataclass(frozen=True)
class Appointment:
    appointment_id: int
    service: str
    starts_at: dt.datetime
    ends_at: dt.datetime
    patient_name: str
    phone: str
    status: str


def _utc(moment: dt.datetime) -> str:
    """Stored times are UTC ISO strings, so text order is time order across daylight-saving changes."""
    return moment.astimezone(dt.UTC).isoformat()


class AppointmentCalendar:
    def __init__(self, clinic: ClinicProfile, path: Path) -> None:
        self.clinic = clinic
        self.path = path
        with self._connect() as connection:
            connection.executescript(SCHEMA)
            connection.execute("PRAGMA journal_mode=WAL")  # readers never hold up a writer's COMMIT

    def _row(self, row: sqlite3.Row) -> Appointment:
        zone = self.clinic.timezone
        return Appointment(row["appointment_id"], row["service"], dt.datetime.fromisoformat(row["starts_at"]).astimezone(zone),
                           dt.datetime.fromisoformat(row["ends_at"]).astimezone(zone), row["patient_name"], row["phone"],
                           row["status"])

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=lock_wait_seconds(), isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as error:  # the write lock stayed taken past the deadline
                if "locked" in str(error) or "busy" in str(error):
                    raise DeadlineExceeded from error
                raise
            try:
                yield connection
                checkpoint()  # past the tool's deadline: roll back rather than commit behind the caller's back
                connection.execute(f"PRAGMA busy_timeout = {round(lock_wait_seconds() * 1000)}")
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise

    def _booked(self, connection: sqlite3.Connection, day: dt.date, skip_id: int | None) -> list[tuple[dt.datetime, dt.datetime]]:
        start = dt.datetime.combine(day, dt.time(0), self.clinic.timezone)
        rows = connection.execute(
            "SELECT appointment_id, starts_at, ends_at FROM appointment"
            " WHERE status = 'booked' AND starts_at >= ? AND starts_at < ?",
            (_utc(start), _utc(start + dt.timedelta(days=1)))).fetchall()
        return [(dt.datetime.fromisoformat(r["starts_at"]), dt.datetime.fromisoformat(r["ends_at"]))
                for r in rows if r["appointment_id"] != skip_id]

    def _free(self, connection: sqlite3.Connection, service: str, day: dt.date, now: dt.datetime,
              skip_id: int | None = None) -> list[dt.datetime]:
        if service not in self.clinic.services:
            raise BookingError(f"we do not book {service!r} by phone")
        hours = self.clinic.opening_hours(day)
        last_day = now.astimezone(self.clinic.timezone).date() + dt.timedelta(days=self.clinic.booking_horizon_days)
        if hours is None or day > last_day:
            return []
        length = dt.timedelta(minutes=self.clinic.services[service].minutes)
        step = dt.timedelta(minutes=self.clinic.slot_minutes)
        booked = self._booked(connection, day, skip_id)
        # Step in UTC, so a day with a daylight-saving change never yields a wall time that does not exist.
        slots, start, close = [], hours[0].astimezone(dt.UTC), hours[1].astimezone(dt.UTC)
        while start + length <= close:
            clash = any(start < b_end and b_start < start + length for b_start, b_end in booked)
            if start >= now + MIN_LEAD and not clash:
                slots.append(start.astimezone(self.clinic.timezone))
            start += step
        return slots

    def free_slots(self, service: str, day: dt.date, now: dt.datetime, moving: int | None = None) -> list[dt.datetime]:
        """Free start times; `moving` is an appointment being rescheduled, whose own slot counts as free."""
        with self._connect() as connection:
            slots = self._free(connection, service, day, now, moving)
        checkpoint()
        return slots

    def next_free_slots(self, service: str, after: dt.date, now: dt.datetime, limit: int = 3) -> list[dt.datetime]:
        """The first free slots on or after a day, for offering alternatives."""
        found: list[dt.datetime] = []
        with self._connect() as connection:
            for offset in range(self.clinic.booking_horizon_days + 1):
                found += self._free(connection, service, after + dt.timedelta(days=offset), now)
                if len(found) >= limit:
                    break
        return found[:limit]

    def _check_slot(self, connection: sqlite3.Connection, service: str, start: dt.datetime, now: dt.datetime,
                    skip_id: int | None = None) -> dt.datetime:
        local = start.astimezone(self.clinic.timezone)
        # Compare instants, not wall times: on the fall-back day 01:30 happens twice, and two datetimes
        # in the same zone compare by wall time.
        free = {slot.astimezone(dt.UTC) for slot in self._free(connection, service, local.date(), now, skip_id)}
        if start.astimezone(dt.UTC) not in free:
            if self.clinic.opening_hours(local.date()) is None:
                reason = self.clinic.closed_dates.get(local.date(), "the clinic is closed that day")
                raise BookingError(f"{local:%A %B} {local.day} is not available: {reason}")
            when = f"{local:%A %B} {local.day} at {local:%I:%M %p}".replace(" 0", " ")
            raise BookingError(f"{when} is not free for that visit")
        length = dt.timedelta(minutes=self.clinic.services[service].minutes)
        return (local.astimezone(dt.UTC) + length).astimezone(self.clinic.timezone)

    def book(self, service: str, start: dt.datetime, patient_name: str, phone: str, now: dt.datetime,
             call_id: str | None = None) -> Appointment:
        if not patient_name.strip() or not phone.strip():
            raise BookingError("a booking needs the patient's name and a phone number")
        with self._write() as connection:
            end = self._check_slot(connection, service, start, now)
            cursor = connection.execute(
                "INSERT INTO appointment (service, starts_at, ends_at, patient_name, phone, status, call_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, 'booked', ?, ?)",
                (service, _utc(start), _utc(end), patient_name.strip(), phone.strip(), call_id, _utc(now)))
            row = connection.execute("SELECT * FROM appointment WHERE appointment_id = ?", (cursor.lastrowid,)).fetchone()
        return self._row(row)

    def upcoming_for(self, phone: str, now: dt.datetime) -> list[Appointment]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM appointment WHERE status = 'booked' AND phone = ? AND starts_at >= ? ORDER BY starts_at",
                (phone.strip(), _utc(now))).fetchall()
        return [self._row(r) for r in rows]

    def all_booked(self) -> list[Appointment]:
        """Every appointment still booked, in time order (for checks and reports)."""
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM appointment WHERE status = 'booked' ORDER BY starts_at").fetchall()
        return [self._row(r) for r in rows]

    def _booked_row(self, connection: sqlite3.Connection, appointment_id: int, phone: str, now: dt.datetime) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM appointment WHERE appointment_id = ? AND phone = ? AND status = 'booked'",
                                 (appointment_id, phone.strip())).fetchone()
        if row is None:
            raise BookingError("I could not find that appointment under this phone number")
        if row["starts_at"] < _utc(now):
            raise BookingError("that appointment has already taken place")
        return row

    def owned(self, appointment_id: int, phone: str, now: dt.datetime) -> Appointment:
        """An upcoming appointment booked under this phone number, or a BookingError."""
        with self._connect() as connection:
            return self._row(self._booked_row(connection, appointment_id, phone, now))

    def reschedule(self, appointment_id: int, phone: str, start: dt.datetime, now: dt.datetime) -> Appointment:
        with self._write() as connection:
            row = self._booked_row(connection, appointment_id, phone, now)
            end = self._check_slot(connection, row["service"], start, now, skip_id=appointment_id)
            connection.execute("UPDATE appointment SET starts_at = ?, ends_at = ? WHERE appointment_id = ?",
                               (_utc(start), _utc(end), appointment_id))
            row = connection.execute("SELECT * FROM appointment WHERE appointment_id = ?", (appointment_id,)).fetchone()
        return self._row(row)

    def cancel(self, appointment_id: int, phone: str, now: dt.datetime) -> Appointment:
        with self._write() as connection:
            self._booked_row(connection, appointment_id, phone, now)
            connection.execute("UPDATE appointment SET status = 'cancelled' WHERE appointment_id = ?", (appointment_id,))
            row = connection.execute("SELECT * FROM appointment WHERE appointment_id = ?", (appointment_id,)).fetchone()
        return self._row(row)
