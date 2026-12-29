"""The receptionist's actions, free of any voice framework.

Each method takes plain strings (what an LLM tool call carries), checks them, acts on the
calendar or the call record, and returns one short sentence for the model to say in its own
words. A refusal raises ToolRefusal with a message that is safe to read to the caller; the voice
layer turns it into a tool error. Times are the clinic's local time.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from receptionist.appointment_calendar import Appointment, AppointmentCalendar, BookingError
from receptionist.call_record import CallRecord
from receptionist.clinic_profile import ClinicProfile


class ToolRefusal(Exception):
    """A request the receptionist cannot carry out as asked; the message tells the caller why."""


@dataclass
class TransferRequest:
    reason: str


@dataclass
class ReceptionistTools:
    clinic: ClinicProfile
    calendar: AppointmentCalendar
    record: CallRecord
    clock: Callable[[], dt.datetime]
    transfers: list[TransferRequest] = field(default_factory=list)

    # ---- parsing -------------------------------------------------------------------------
    def _service(self, service: str) -> str:
        key = service.strip().lower()
        if key in self.clinic.services:
            return key
        for item in self.clinic.services.values():
            if key and (key in item.name or item.name in key):
                return item.key
        names = ", ".join(s.name for s in self.clinic.services.values())
        raise ToolRefusal(f"we book these visits by phone: {names}")

    def _day(self, date: str) -> dt.date:
        try:
            day = dt.date.fromisoformat(date.strip())
        except ValueError:
            raise ToolRefusal(f"the date {date!r} is not in YYYY-MM-DD form") from None
        today = self.clock().astimezone(self.clinic.timezone).date()
        if day < today:
            raise ToolRefusal(f"{day:%A %B %d} is in the past; today is {today:%A %B %d}")
        return day

    def _start(self, date: str, time: str) -> dt.datetime:
        day = self._day(date)
        try:
            clock = dt.time.fromisoformat(time.strip())
        except ValueError:
            raise ToolRefusal(f"the time {time!r} is not in 24-hour HH:MM form") from None
        return dt.datetime.combine(day, clock, self.clinic.timezone)

    @staticmethod
    def _phone(phone: str) -> str:
        digits = re.sub(r"\D", "", phone)
        if not 7 <= len(digits) <= 15:
            raise ToolRefusal("I need a full phone number, with the area code")
        return digits

    @staticmethod
    def _when(moment: dt.datetime) -> str:
        return f"{moment:%A %B} {moment.day} at {moment:%I:%M %p}".replace(" 0", " ")

    def _say(self, appointment: Appointment) -> str:
        return (f"appointment {appointment.appointment_id}: {self.clinic.services[appointment.service].name} "
                f"on {self._when(appointment.starts_at)}")

    # ---- actions -------------------------------------------------------------------------
    def check_availability(self, service: str, date: str) -> str:
        key, day = self._service(service), self._day(date)
        now = self.clock()
        slots = self.calendar.free_slots(key, day, now)
        if slots:
            shown = ", ".join(f"{s:%I:%M %p}".lstrip("0") for s in slots[:6])
            more = f" and {len(slots) - 6} more" if len(slots) > 6 else ""
            return f"Free times for a {self.clinic.services[key].name} on {day:%A %B} {day.day}: {shown}{more}."
        nearest = self.calendar.next_free_slots(key, day + dt.timedelta(days=1), now)
        why = self.clinic.closed_dates.get(day) or ("closed" if self.clinic.opening_hours(day) is None else "fully booked")
        if not nearest:
            return f"{day:%A %B} {day.day} is {why}, and nothing is free in the next {self.clinic.booking_horizon_days} days."
        return f"{day:%A %B} {day.day} is {why}. The nearest free times are: " + "; ".join(self._when(s) for s in nearest) + "."

    def book_appointment(self, service: str, date: str, time: str, patient_name: str, phone: str) -> str:
        self.record.note_intent("book")
        key, start, number = self._service(service), self._start(date, time), self._phone(phone)
        try:
            appointment = self.calendar.book(key, start, patient_name, number, self.clock(), self.record.call_id)
        except BookingError as error:
            raise ToolRefusal(str(error)) from None
        self.record.caller_name = patient_name.strip()
        self.record.appointment_ids.append(appointment.appointment_id)
        self.record.set_outcome("booked")
        return f"Booked {self._say(appointment)}, for {appointment.patient_name}."

    def find_appointments(self, phone: str) -> str:
        number = self._phone(phone)
        found = self.calendar.upcoming_for(number, self.clock())
        if not found:
            return "There are no upcoming appointments under that phone number."
        return "Upcoming: " + "; ".join(self._say(a) for a in found) + "."

    def reschedule_appointment(self, appointment_id: int, phone: str, date: str, time: str) -> str:
        self.record.note_intent("reschedule")
        start, number = self._start(date, time), self._phone(phone)
        try:
            appointment = self.calendar.reschedule(int(appointment_id), number, start, self.clock())
        except BookingError as error:
            raise ToolRefusal(str(error)) from None
        if appointment.appointment_id not in self.record.appointment_ids:
            self.record.appointment_ids.append(appointment.appointment_id)
        self.record.set_outcome("rescheduled")
        return f"Moved to {self._when(appointment.starts_at)}: {self._say(appointment)}."

    def cancel_appointment(self, appointment_id: int, phone: str) -> str:
        self.record.note_intent("cancel")
        try:
            appointment = self.calendar.cancel(int(appointment_id), self._phone(phone))
        except BookingError as error:
            raise ToolRefusal(str(error)) from None
        if appointment.appointment_id not in self.record.appointment_ids:
            self.record.appointment_ids.append(appointment.appointment_id)
        self.record.set_outcome("cancelled")
        return f"Cancelled {self._say(appointment)}."

    def take_message(self, caller_name: str, phone: str, message: str) -> str:
        self.record.note_intent("message")
        if not message.strip():
            raise ToolRefusal("the message is empty")
        self.record.caller_name = caller_name.strip() or self.record.caller_name
        self.record.message = f"{message.strip()} (call back: {self._phone(phone)})"
        self.record.set_outcome("message_taken")
        return f"Message saved for {self.clinic.phone_for_humans}; they will call back on the next working day."

    def transfer_to_human(self, reason: str) -> str:
        self.record.note_intent("transfer")
        self.transfers.append(TransferRequest(reason.strip() or "caller asked"))
        self.record.set_outcome("transferred")
        return f"Transferring the caller to {self.clinic.phone_for_humans}."

    def lookup_clinic_info(self, topic: str) -> str:
        """The clinic's own answer on a topic, or a plain 'not on file' so the model does not guess."""
        self.record.note_intent("question")
        words = set(re.findall(r"[a-z]+", topic.lower()))
        best = max(self.clinic.faq, key=lambda key: len(words & set(re.findall(r"[a-z]+", key))), default=None)
        if best is None or not words & set(re.findall(r"[a-z]+", best)):
            return "Nothing on file about that. Offer to take a message or transfer the caller; do not guess."
        if self.record.outcome == "abandoned":  # a question never hides a booking or a message
            self.record.set_outcome("answered")
        return self.clinic.faq[best]
