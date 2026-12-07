"""Deterministic tests of the code-owned booking core (no LLM, no network, no real bookings).

These prove guards, state transitions and exactly-once writes. They do NOT prove the
model interprets callers correctly; see test_agent_llm.py for that.
"""

from __future__ import annotations

import asyncio

import pytest

from booking import BookingDesk, BookingRefused
from cal_tools import CalError
from conftest import FakeCal, future_day, slot


def desk_for(cal) -> BookingDesk:
    desk = BookingDesk(cal, fallback_email=lambda d: f"clinic+{d}@example.com")
    # The caller said these numbers earlier in the call (phones are only accepted if heard).
    desk.note_user_text("my number is 0314 2959358, my brother's is 0300 1234567")
    return desk


def details(day, time="16:00", **over):
    d = dict(service="Cleaning", date=day.isoformat(), time=time, name="Umair Ashraf", phone="0314 2959358")
    d.update(over)
    return d


async def reviewed(desk, day, **over):
    desk.note_user_message()              # caller gave the last detail
    await desk.review(**details(day, **over))
    desk.note_user_message()              # caller's later "yes"


# 1/2. service, date and time captured whether given at once or over several turns -> one review
async def test_review_holds_complete_details(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    out = await desk.review(**details(day))
    assert out.startswith("READY_TO_CONFIRM")
    assert desk.draft.service == "Cleaning" and desk.draft.phone == "+923142959358"
    assert desk.status == "reviewed"


# 3. "yes" with missing details cannot authorize a booking
async def test_missing_details_refused_and_nothing_booked(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    with pytest.raises(BookingRefused, match="MISSING: phone"):
        await desk.review(**details(day, phone=""))
    desk.note_user_message()
    with pytest.raises(BookingRefused, match="MISSING"):
        await desk.book(**details(day, name=""))
    assert cal.book_calls == []


# 3. booking without a review is refused
async def test_book_without_review_refused(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    desk.note_user_message()
    with pytest.raises(BookingRefused, match="NOT_REVIEWED"):
        await desk.book(**details(day))
    assert cal.book_calls == []


# 3. review and book in the same turn is refused; a later reply ("yes") authorizes
async def test_approval_needs_later_caller_message(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    desk.note_user_message()
    await desk.review(**details(day))
    with pytest.raises(BookingRefused, match="WAIT_FOR_REPLY"):
        await desk.book(**details(day))
    assert cal.book_calls == []
    desk.note_user_message()  # "yes"
    out = await desk.book(**details(day))
    assert out.startswith("BOOKED") and "uid-1" not in out  # internal ids are never spoken
    assert desk.booking_uid == "uid-1"


# 6. a corrected time/name/phone after review must be re-reviewed before booking
@pytest.mark.parametrize("change", [{"time": "16:30"}, {"name": "Umer Ashraf"}, {"phone": "0300 1234567"}])
async def test_correction_after_review_requires_new_review(day, change):
    cal = FakeCal([slot(day, "16:00"), slot(day, "16:30")])
    desk = desk_for(cal)
    await reviewed(desk, day)
    with pytest.raises(BookingRefused, match="CHANGED"):
        await desk.book(**details(day, **change))
    assert cal.book_calls == []
    await desk.review(**details(day, **change))
    desk.note_user_message()
    assert (await desk.book(**details(day, **change))).startswith("BOOKED")
    assert len(cal.book_calls) == 1


# 6. restating an unchanged detail (case/spacing) is a no-op, not a change
async def test_restated_same_details_still_match(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    await reviewed(desk, day)
    out = await desk.book(**details(day, name="umair  ashraf", service="cleaning", phone="+92 314 2959358"))
    assert out.startswith("BOOKED")


# 12. repeated "yes" / repeated tool calls never create a second booking
async def test_repeated_confirmation_books_once(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    await reviewed(desk, day)
    first = await desk.book(**details(day))
    desk.note_user_message()  # caller says "yes" again
    second = await desk.book(**details(day))
    assert first.startswith("BOOKED") and second.startswith("ALREADY_BOOKED")
    assert len(cal.book_calls) == 1


async def test_concurrent_duplicate_calls_book_once(day):
    cal = FakeCal([slot(day, "16:00")], book_delay=0.05)
    desk = desk_for(cal)
    await reviewed(desk, day)
    outs = await asyncio.gather(desk.book(**details(day)), desk.book(**details(day)))
    assert sorted(o.split()[0].rstrip(":") for o in outs) == ["ALREADY_BOOKED", "BOOKED"]
    assert len(cal.book_calls) == 1


# 10. expired credentials: honest failure, nothing claimed, details kept for a retry
async def test_auth_error_preserves_details(day):
    cal = FakeCal([slot(day, "16:00")], book_error=CalError("auth", "Your api key is expired"))
    desk = desk_for(cal)
    await reviewed(desk, day)
    with pytest.raises(BookingRefused, match="AUTH_ERROR.*Nothing was booked"):
        await desk.book(**details(day))
    assert desk.status == "reviewed" and desk.draft is not None and desk.booking_uid is None


async def test_slots_api_failure_is_reported(day):
    desk = desk_for(FakeCal(slots_error=CalError("unavailable", "ConnectError")))
    with pytest.raises(BookingRefused, match="SYSTEM_DOWN"):
        await desk.availability(day.isoformat(), "16:00")


async def test_slot_taken_at_booking_time(day):
    cal = FakeCal([slot(day, "16:00")], book_error=CalError("slot_unavailable", "booked"))
    desk = desk_for(cal)
    await reviewed(desk, day)
    with pytest.raises(BookingRefused, match="NOT_AVAILABLE"):
        await desk.book(**details(day))
    assert desk.status == "collecting" and desk.booking_uid is None


# 11. timeout after sending: outcome unknown -> verify read-only, never re-send
async def test_unconfirmed_write_is_never_retried(day):
    cal = FakeCal([slot(day, "16:00")], book_error=CalError("unconfirmed", "ReadTimeout"))
    desk = desk_for(cal)
    await reviewed(desk, day)
    with pytest.raises(BookingRefused, match="UNCONFIRMED.*Do NOT try to book again"):
        await desk.book(**details(day))
    desk.note_user_message()  # caller: "can you try again?"
    with pytest.raises(BookingRefused, match="UNCONFIRMED"):
        await desk.book(**details(day))
    with pytest.raises(BookingRefused, match="UNCONFIRMED"):
        await desk.review(**details(day))
    assert len(cal.book_calls) == 1


async def test_unconfirmed_write_found_by_verification(day):
    cal = FakeCal([slot(day, "16:00")], book_error=CalError("unconfirmed", "ReadTimeout"), found_uid="uid-x")
    desk = desk_for(cal)
    await reviewed(desk, day)
    out = await desk.book(**details(day))
    assert out.startswith("BOOKED") and desk.booking_uid == "uid-x"
    assert len(cal.book_calls) == 1


# 13. a barge-in cancelling the tool must not abort the write or lose its outcome
async def test_cancelled_tool_still_records_booking(day):
    cal = FakeCal([slot(day, "16:00")], book_delay=0.1)
    desk = desk_for(cal)
    await reviewed(desk, day)
    task = asyncio.ensure_future(asyncio.shield(desk.book(**details(day))))  # as the tool does
    await asyncio.sleep(0.02)
    task.cancel()
    await asyncio.sleep(0.15)
    assert desk.status == "booked" and desk.booking_uid == "uid-1"
    desk.note_user_message()
    assert (await desk.book(**details(day))).startswith("ALREADY_BOOKED")
    assert len(cal.book_calls) == 1


# 9. slow availability lookup still returns the real answer
async def test_slow_availability_returns_real_slots(day):
    desk = desk_for(FakeCal([slot(day, "16:00")], slots_delay=0.3))
    assert (await desk.availability(day.isoformat(), "16:00")).startswith("AVAILABLE")


async def test_unavailable_time_offers_nearest(day):
    desk = desk_for(FakeCal([slot(day, "15:00"), slot(day, "17:30"), slot(day, "10:00")]))
    out = await desk.availability(day.isoformat(), "16:00")
    assert out.startswith("NOT_AVAILABLE") and "3:00 PM" in out and "5:30 PM" in out


async def test_email_must_be_read_back_first(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    with pytest.raises(BookingRefused, match="EMAIL_NOT_CONFIRMED"):
        await desk.review(**details(day, email="mike@gmail.com"))
    desk.note_email("m i k e at gmail dot com")
    desk.note_user_message()  # caller: "yes, that's my email"
    assert (await desk.review(**details(day, email="mike@gmail.com"))).startswith("READY_TO_CONFIRM")


async def test_fallback_email_uses_phone_digits(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    await reviewed(desk, day)
    await desk.book(**details(day))
    start, name, email, phone, service = cal.book_calls[0]
    assert email == "clinic+923142959358@example.com" and phone == "+923142959358" and service == "Cleaning"


async def test_past_time_refused():
    cal = FakeCal([])
    desk = desk_for(cal)
    with pytest.raises(BookingRefused, match="INVALID: that time has passed"):
        await desk.review(**details(future_day(-1)))
    assert cal.book_calls == []


def test_phone_readback_from_spoken_digits():
    desk = desk_for(FakeCal([]))
    assert desk.phone_readback("0300 1234567") == "0 3 0 0, 1 2 3, 4 5 6 7"
    with pytest.raises(BookingRefused, match="INVALID_PHONE"):
        desk.phone_readback("0300 12")


# 2/5. review in the same reply as a pending read-back would go unheard -> refused until the caller answers
async def test_review_waits_for_pending_readback(day):
    cal = FakeCal([slot(day, "16:00")])
    desk = desk_for(cal)
    desk.note_user_message()              # caller gives the phone number
    desk.phone_readback("0314 2959358")
    with pytest.raises(BookingRefused, match="WAIT_FOR_REPLY"):
        await desk.review(**details(day))
    desk.note_user_message()              # "yes, that's right"
    assert (await desk.review(**details(day))).startswith("READY_TO_CONFIRM")


# a time change after a completed booking must surface the existing booking (no silent second booking)
async def test_review_after_booking_flags_existing_booking(day):
    cal = FakeCal([slot(day, "16:00"), slot(day, "17:00")])
    desk = desk_for(cal)
    await reviewed(desk, day)
    await desk.book(**details(day))
    desk.note_user_message()  # "actually make it 5"
    out = await desk.review(**details(day, time="17:00"))
    assert out.startswith("EXISTING_BOOKING") and "review_reschedule" in out and "booking=B1" in out
    assert len(cal.book_calls) == 1 and desk.status == "booked" and desk.draft is None
    # a genuinely additional visit is still possible, but only when asked for explicitly
    out = await desk.review(**details(day, time="17:00"), add_another=True)
    assert out.startswith("READY_TO_CONFIRM")


def test_parse_start_accepts_seconds():
    from booking import parse_start
    assert parse_start("2030-01-02", "16:00:00") == parse_start("2030-01-02", "16:00")
    with pytest.raises(BookingRefused, match="INVALID"):
        parse_start("2030-01-02", "4pm")
