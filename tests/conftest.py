from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from receptionist.appointment_calendar import AppointmentCalendar
from receptionist.call_record import CallRecord
from receptionist.clinic_profile import DEFAULT_CLINIC, ClinicProfile, load_clinic
from receptionist.receptionist_tools import ReceptionistTools

# Monday 2027-01-04, 09:00 in New York: a fixed "now" so every test sees the same calendar.
NOW = dt.datetime(2027, 1, 4, 9, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5)))


@pytest.fixture
def clinic() -> ClinicProfile:
    return load_clinic(DEFAULT_CLINIC)


@pytest.fixture
def calendar(clinic: ClinicProfile, tmp_path: Path) -> AppointmentCalendar:
    return AppointmentCalendar(clinic, tmp_path / "calendar.sqlite")


@pytest.fixture
def tools(clinic: ClinicProfile, calendar: AppointmentCalendar) -> ReceptionistTools:
    return ReceptionistTools(clinic, calendar, CallRecord("call-1", NOW), clock=lambda: NOW)
