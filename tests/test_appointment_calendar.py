from __future__ import annotations

import datetime as dt
import threading

import pytest

from receptionist.appointment_calendar import AppointmentCalendar, BookingError
from receptionist.clinic_profile import ClinicProfile
from receptionist.tool_deadline import DeadlineExceeded, tool_deadline
from tests.conftest import NOW


def at(clinic: ClinicProfile, day: str, clock: str) -> dt.datetime:
    return dt.datetime.combine(dt.date.fromisoformat(day), dt.time.fromisoformat(clock), clinic.timezone)


def test_slots_fit_inside_opening_hours(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    friday = dt.date(2027, 1, 8)  # open 08:30-14:00
    slots = calendar.free_slots("whitening", friday, NOW)  # 90 minutes
    assert slots[0] == at(clinic, "2027-01-08", "08:30")
    assert slots[-1] == at(clinic, "2027-01-08", "12:30")  # ends exactly at closing


def test_closed_days_and_holidays_have_no_slots(calendar: AppointmentCalendar) -> None:
    assert calendar.free_slots("checkup", dt.date(2027, 1, 9), NOW) == []   # Saturday
    assert calendar.free_slots("checkup", dt.date(2027, 1, 18), NOW) == []  # staff training


def test_no_slot_within_the_next_hour(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    slots = calendar.free_slots("consultation", dt.date(2027, 1, 4), NOW)  # now is 09:00
    assert slots[0] == at(clinic, "2027-01-04", "10:00")


def test_booking_takes_the_slot_and_overlaps_are_refused(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    calendar.book("checkup", at(clinic, "2027-01-05", "10:00"), "Ana Silva", "5550101", NOW)
    with pytest.raises(BookingError, match="not free"):
        calendar.book("consultation", at(clinic, "2027-01-05", "10:30"), "Ben Ode", "5550102", NOW)
    free = calendar.free_slots("consultation", dt.date(2027, 1, 5), NOW)
    assert at(clinic, "2027-01-05", "10:00") not in free and at(clinic, "2027-01-05", "11:00") in free


def test_a_closed_day_is_named_in_the_refusal(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    with pytest.raises(BookingError, match="staff training"):
        calendar.book("checkup", at(clinic, "2027-01-18", "10:00"), "Ana Silva", "5550101", NOW)


def test_reschedule_may_overlap_its_own_old_slot(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    booked = calendar.book("checkup", at(clinic, "2027-01-05", "10:00"), "Ana Silva", "5550101", NOW)
    moved = calendar.reschedule(booked.appointment_id, "5550101", at(clinic, "2027-01-05", "10:30"), NOW)
    assert moved.starts_at == at(clinic, "2027-01-05", "10:30")


def test_another_phone_cannot_cancel(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    booked = calendar.book("checkup", at(clinic, "2027-01-05", "10:00"), "Ana Silva", "5550101", NOW)
    with pytest.raises(BookingError, match="could not find"):
        calendar.cancel(booked.appointment_id, "5559999")
    assert calendar.cancel(booked.appointment_id, "5550101").status == "cancelled"
    assert at(clinic, "2027-01-05", "10:00") in calendar.free_slots("checkup", dt.date(2027, 1, 5), NOW)


def test_two_calls_racing_for_one_slot_book_it_once(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    start = at(clinic, "2027-01-06", "15:00")
    outcomes: list[str] = []

    def caller(name: str) -> None:
        try:
            calendar.book("checkup", start, name, "5550100", NOW)
            outcomes.append("booked")
        except BookingError:
            outcomes.append("refused")

    threads = [threading.Thread(target=caller, args=(f"caller {i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["booked"] + ["refused"] * 7


def test_next_free_slots_skip_closed_days(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    nearest = calendar.next_free_slots("checkup", dt.date(2027, 1, 9), NOW, limit=2)  # Saturday
    assert [s.date() for s in nearest] == [dt.date(2027, 1, 11)] * 2  # Monday


def test_a_write_past_its_deadline_rolls_back(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    with pytest.raises(DeadlineExceeded), tool_deadline(0.05, stall=0.2):
        calendar.book("checkup", at(clinic, "2027-01-05", "10:00"), "Ana Silva", "5550101", NOW)
    assert calendar.all_booked() == []


def test_a_write_inside_its_deadline_commits(calendar: AppointmentCalendar, clinic: ClinicProfile) -> None:
    with tool_deadline(5.0):
        calendar.book("checkup", at(clinic, "2027-01-05", "10:00"), "Ana Silva", "5550101", NOW)
    assert len(calendar.all_booked()) == 1


def test_times_keep_their_order_across_the_daylight_saving_change(calendar: AppointmentCalendar,
                                                                   clinic: ClinicProfile) -> None:
    # US clocks go forward on Sunday 2027-03-14; Friday is EST (-05:00), Monday is EDT (-04:00).
    march = at(clinic, "2027-03-01", "09:00")  # inside the 60-day booking window
    friday_late = at(clinic, "2027-03-12", "13:30")
    monday_early = at(clinic, "2027-03-15", "08:30")
    calendar.book("consultation", monday_early, "Ana Silva", "5550101", march)
    calendar.book("consultation", friday_late, "Ben Ode", "5550102", march)
    assert [a.starts_at for a in calendar.all_booked()] == [friday_late, monday_early]
    assert monday_early.utcoffset() == dt.timedelta(hours=-4)
    assert calendar.free_slots("consultation", dt.date(2027, 3, 15), march)[0] == at(clinic, "2027-03-15", "09:00")
