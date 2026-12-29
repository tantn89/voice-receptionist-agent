from __future__ import annotations

import pytest

from receptionist.receptionist_tools import ReceptionistTools, ToolRefusal


def test_book_then_find_then_cancel(tools: ReceptionistTools) -> None:
    said = tools.book_appointment("check-up", "2027-01-05", "10:00", "Ana Silva", "(555) 010-1234")
    assert "Booked appointment 1" in said and "Tuesday January 5 at 10:00 AM" in said
    assert "appointment 1" in tools.find_appointments("555-010-1234")
    assert "Cancelled" in tools.cancel_appointment(1, "5550101234")
    assert tools.record.intents == ["book", "cancel"] and tools.record.outcome == "cancelled"
    assert tools.record.appointment_ids == [1]


def test_service_names_are_matched_loosely(tools: ReceptionistTools) -> None:
    assert "whitening" in tools.check_availability("whitening", "2027-01-05")
    with pytest.raises(ToolRefusal, match="we book these visits"):
        tools.check_availability("root canal", "2027-01-05")


def test_bad_dates_and_times_are_refused_with_a_reason(tools: ReceptionistTools) -> None:
    with pytest.raises(ToolRefusal, match="YYYY-MM-DD"):
        tools.check_availability("checkup", "next tuesday")
    with pytest.raises(ToolRefusal, match="in the past"):
        tools.check_availability("checkup", "2027-01-01")
    with pytest.raises(ToolRefusal, match="HH:MM"):
        tools.book_appointment("checkup", "2027-01-05", "2pm", "Ana", "5550101234")


def test_short_phone_numbers_are_refused(tools: ReceptionistTools) -> None:
    with pytest.raises(ToolRefusal, match="area code"):
        tools.find_appointments("0101")


def test_a_closed_day_offers_the_nearest_free_times(tools: ReceptionistTools) -> None:
    said = tools.check_availability("checkup", "2027-01-18")
    assert "staff training" in said and "Tuesday January 19" in said


def test_a_taken_slot_is_a_refusal_not_a_crash(tools: ReceptionistTools) -> None:
    tools.book_appointment("checkup", "2027-01-05", "10:00", "Ana Silva", "5550101234")
    with pytest.raises(ToolRefusal, match="not free"):
        tools.book_appointment("checkup", "2027-01-05", "10:00", "Ben Ode", "5550109999")


def test_message_and_transfer_set_the_outcome(tools: ReceptionistTools) -> None:
    tools.take_message("Ben Ode", "555 010 9999", "Question about my bill")
    assert tools.record.outcome == "message_taken" and "5550109999" in (tools.record.message or "")
    tools.transfer_to_human("billing question")
    assert tools.record.outcome == "transferred" and tools.transfers[0].reason == "billing question"


def test_an_answered_question_does_not_hide_a_booking(tools: ReceptionistTools) -> None:
    tools.book_appointment("checkup", "2027-01-05", "10:00", "Ana Silva", "5550101234")
    assert "free parking" in tools.lookup_clinic_info("parking")
    assert tools.record.outcome == "booked" and tools.record.intents == ["book", "question"]


def test_lookup_answers_only_from_the_clinic_facts(tools: ReceptionistTools) -> None:
    assert "PPO" in tools.lookup_clinic_info("do you take my insurance")
    assert tools.record.outcome == "answered"
    assert "Nothing on file" in tools.lookup_clinic_info("do you do braces for adults")
