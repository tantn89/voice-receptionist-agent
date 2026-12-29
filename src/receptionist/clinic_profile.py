"""The business the receptionist answers for: hours, services and the only answers it may give."""

from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


@dataclass(frozen=True)
class Service:
    key: str
    name: str
    minutes: int
    price: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClinicProfile:
    name: str
    timezone: ZoneInfo
    address: str
    phone_for_humans: str
    slot_minutes: int
    booking_horizon_days: int
    hours: dict[str, tuple[dt.time, dt.time]]
    closed_dates: dict[dt.date, str]
    services: dict[str, Service]
    faq: dict[str, str]

    def opening_hours(self, day: dt.date) -> tuple[dt.datetime, dt.datetime] | None:
        """Local open and close times of a day, or None when the clinic is closed."""
        if day in self.closed_dates:
            return None
        span = self.hours.get(WEEKDAYS[day.weekday()])
        if span is None:
            return None
        start, end = span
        return (dt.datetime.combine(day, start, self.timezone), dt.datetime.combine(day, end, self.timezone))

    def hours_text(self) -> str:
        parts = []
        for day in WEEKDAYS:
            span = self.hours.get(day)
            parts.append(f"{day.title()} {span[0]:%H:%M}-{span[1]:%H:%M}" if span else f"{day.title()} closed")
        return "; ".join(parts)


def _clock(value: str) -> dt.time:
    return dt.time.fromisoformat(value)


def load_clinic(path: Path) -> ClinicProfile:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    hours = {}
    for day, span in raw.get("hours", {}).items():
        if day not in WEEKDAYS:
            raise ValueError(f"unknown weekday {day!r} in {path}")
        start, end = _clock(span[0]), _clock(span[1])
        if start >= end:
            raise ValueError(f"{day}: opening {start} is not before closing {end}")
        hours[day] = (start, end)
    services = {s["key"]: Service(s["key"], s["name"], int(s["minutes"]), s["price"],
                                  tuple(a.lower() for a in s.get("aliases", [])))
                for s in raw["services"]}
    slot = int(raw["slot_minutes"])
    if slot <= 0:
        raise ValueError(f"slot_minutes must be positive, got {slot}")
    for service in services.values():
        if service.minutes <= 0:
            raise ValueError(f"service {service.key} must last a positive number of minutes")
        if service.minutes % slot:
            raise ValueError(f"service {service.key} lasts {service.minutes} min, not a multiple of the {slot}-min slot")
    return ClinicProfile(
        name=raw["name"],
        timezone=ZoneInfo(raw["timezone"]),
        address=raw["address"],
        phone_for_humans=raw["phone_for_humans"],
        slot_minutes=slot,
        booking_horizon_days=int(raw["booking_horizon_days"]),
        hours=hours,
        closed_dates={dt.date.fromisoformat(c["date"]): c["reason"] for c in raw.get("closed_dates", [])},
        services=services,
        faq={f["topic"]: f["answer"] for f in raw.get("faq", [])},
    )


DEFAULT_CLINIC = Path(__file__).resolve().parents[2] / "clinic" / "bright-smile-dental.toml"
