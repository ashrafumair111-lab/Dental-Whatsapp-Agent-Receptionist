"""Deterministic tests of rescheduling (no LLM, no network, no real appointment is moved).

Same rules as booking: the move is reviewed, needs the caller's LATER reply, is written
exactly once, and an unknown outcome is never retried.
"""

from __future__ import annotations

import asyncio

import pytest

from booking import BookingDesk, BookingRefused
from cal_tools import CalError
from conftest import FakeCal, future_day, slot

PHONE = "0314 2959358"
ALIAS = "clinic+923142959358@example.com"


def desk_for(cal) -> BookingDesk:
    desk = BookingDesk(cal, fallback_email=lambda d: f"clinic+{d}@example.com")
    # The caller said these numbers earlier in the call (phones are only accepted if heard).
    desk.note_user_text("my number is 0314 2959358, my brother's is 0300 1234567")
    return desk


def with_booking(day, *, free=("17:00", "18:00"), **kw) -> FakeCal:
    existing = {ALIAS: [{"uid": "old-1", "start": slot(day, "16:00"), "service": "Cleaning"}]}
    return FakeCal([slot(day, t) for t in free], existing=existing, **kw)


async def to_review(desk, day, time="17:00"):
    desk.note_user_message()                       # "I want to move my appointment"
    found = await desk.find_bookings(PHONE)
    assert found.startswith("FOUND") and "B1" in found
    desk.note_user_message()                       # "to 5 PM"
    out = await desk.review_move("B1", day.isoformat(), time)
    return out


async def test_find_by_phone_lists_upcoming_bookings(day):
    cal = with_booking(day)
    desk = desk_for(cal)
    out = await desk.find_bookings(PHONE)
    assert cal.lookups == [ALIAS]
    assert "B1" in out and "4:00 PM" in out and "old-1" not in out   # refs, never raw ids


async def test_none_found_is_honest(day):
    desk = desk_for(FakeCal([]))
    out = await desk.find_bookings(PHONE)
    assert out.startswith("NONE_FOUND")


async def test_unconfirmed_email_is_not_used_for_lookup(day):
    desk = desk_for(with_booking(day))
    with pytest.raises(BookingRefused, match="EMAIL_NOT_CONFIRMED"):
        await desk.find_bookings(PHONE, "someone@gmail.com")


async def test_lookup_failure_reported(day):
    desk = desk_for(with_booking(day, lookup_error=CalError("unavailable", "timeout")))
    with pytest.raises(BookingRefused, match="SYSTEM_DOWN"):
        await desk.find_bookings(PHONE)


async def test_move_needs_review_then_later_yes(day):
    cal = with_booking(day)
    desk = desk_for(cal)
    out = await to_review(desk, day)
    assert out.startswith("READY_TO_MOVE")
    with pytest.raises(BookingRefused, match="WAIT_FOR_REPLY"):   # same turn as the question
        await desk.apply_move("B1", day.isoformat(), "17:00")
    assert cal.move_calls == []
    desk.note_user_message()                                       # "yes"
    out = await desk.apply_move("B1", day.isoformat(), "17:00")
    assert out.startswith("MOVED") and cal.move_calls == [("old-1", slot(day, "17:00"))]
    assert desk.known["B1"].uid == "moved-1" and desk.known["B1"].start == slot(day, "17:00")


async def test_move_without_review_refused(day):
    cal = with_booking(day)
    desk = desk_for(cal)
    await desk.find_bookings(PHONE)
    desk.note_user_message()
    with pytest.raises(BookingRefused, match="NOT_REVIEWED"):
        await desk.apply_move("B1", day.isoformat(), "17:00")
    assert cal.move_calls == []


async def test_changed_time_after_review_refused(day):
    cal = with_booking(day)
    desk = desk_for(cal)
    await to_review(desk, day, "17:00")
    desk.note_user_message()
    with pytest.raises(BookingRefused, match="CHANGED"):
        await desk.apply_move("B1", day.isoformat(), "18:00")
    assert cal.move_calls == []


async def test_repeated_yes_moves_once(day):
    cal = with_booking(day)
    desk = desk_for(cal)
    await to_review(desk, day)
    desk.note_user_message()
    await desk.apply_move("B1", day.isoformat(), "17:00")
    desk.note_user_message()
    out = await desk.apply_move("B1", day.isoformat(), "17:00")
    assert out.startswith("ALREADY_MOVED") and len(cal.move_calls) == 1


async def test_concurrent_moves_write_once(day):
    cal = with_booking(day)
    desk = desk_for(cal)
    await to_review(desk, day)
    desk.note_user_message()
    results = await asyncio.gather(*(desk.apply_move("B1", day.isoformat(), "17:00") for _ in range(3)),
                                   return_exceptions=True)
    assert len(cal.move_calls) == 1
    assert sum(1 for r in results if isinstance(r, str) and r.startswith("MOVED")) == 1


async def test_taken_slot_refused_at_review(day):
    cal = with_booking(day)
    desk = desk_for(cal)
    with pytest.raises(BookingRefused, match="NOT_AVAILABLE"):
        await to_review(desk, day, "19:00")
    assert desk.move is None


async def test_same_time_is_a_no_op(day):
    desk = desk_for(with_booking(day))
    out = await to_review(desk, day, "16:00")
    assert out.startswith("SAME_TIME") and desk.move is None


async def test_unknown_ref_refused(day):
    desk = desk_for(with_booking(day))
    with pytest.raises(BookingRefused, match="UNKNOWN_BOOKING"):
        await desk.review_move("B7", day.isoformat(), "17:00")


async def test_unconfirmed_move_never_retried(day):
    cal = with_booking(day, move_error=CalError("unconfirmed", "ReadTimeout"))
    desk = desk_for(cal)
    await to_review(desk, day)
    desk.note_user_message()
    with pytest.raises(BookingRefused, match="UNCONFIRMED"):
        await desk.apply_move("B1", day.isoformat(), "17:00")
    desk.note_user_message()                       # "try again"
    with pytest.raises(BookingRefused, match="UNCONFIRMED"):
        await desk.review_move("B1", day.isoformat(), "17:00")
    with pytest.raises(BookingRefused, match="UNCONFIRMED"):
        await desk.apply_move("B1", day.isoformat(), "17:00")
    assert len(cal.move_calls) == 1


async def test_unconfirmed_move_verified_by_lookup(day):
    cal = with_booking(day, move_error=CalError("unconfirmed", "ReadTimeout"), found_uid="new-9")
    desk = desk_for(cal)
    await to_review(desk, day)
    desk.note_user_message()
    out = await desk.apply_move("B1", day.isoformat(), "17:00")
    assert out.startswith("MOVED") and desk.known["B1"].uid == "new-9"


@pytest.mark.parametrize("kind,code", [("auth", "AUTH_ERROR"), ("invalid", "INVALID"),
                                       ("unavailable", "SYSTEM_DOWN")])
async def test_failed_move_keeps_original(day, kind, code):
    cal = with_booking(day, move_error=CalError(kind, "x"))
    desk = desk_for(cal)
    await to_review(desk, day)
    desk.note_user_message()
    with pytest.raises(BookingRefused, match=code) as err:
        await desk.apply_move("B1", day.isoformat(), "17:00")
    assert "original appointment stands" in str(err.value) or code == "SYSTEM_DOWN"
    assert desk.known["B1"].uid == "old-1" and desk.known["B1"].start == slot(day, "16:00")


async def test_move_booking_made_in_this_call(day):
    """Book, then 'actually make it 5' -> moved, not double-booked."""
    cal = FakeCal([slot(day, "16:00"), slot(day, "17:00")])
    desk = desk_for(cal)
    details = dict(service="Cleaning", date=day.isoformat(), time="16:00", name="Umair Ashraf", phone=PHONE)
    desk.note_user_message()
    await desk.review(**details)
    desk.note_user_message()
    await desk.book(**details)
    desk.note_user_message()                       # "make it 5 instead"
    out = await desk.review(**{**details, "time": "17:00"})
    assert "booking=B1" in out
    out = await desk.review_move("B1", day.isoformat(), "17:00")
    assert out.startswith("READY_TO_MOVE")
    desk.note_user_message()                       # "yes"
    await desk.apply_move("B1", day.isoformat(), "17:00")
    assert len(cal.book_calls) == 1 and cal.move_calls == [("uid-1", slot(day, "17:00"))]
    assert desk.booked.start == slot(day, "17:00") and desk.booking_uid == "moved-1"
    assert "5:00 PM" in desk.facts()
