"""Deterministic tests: the agent may only use or speak a phone number the caller actually said.

Regression for live calls where the agent said "your number is 0340 7..." with no number given.
No LLM, no network.
"""

from __future__ import annotations

import pytest

import agent
from booking import BookingDesk, BookingRefused, digits_heard
from conftest import FakeCal, slot


def fresh_desk(cal=None) -> BookingDesk:
    return BookingDesk(cal or FakeCal([]), fallback_email=lambda d: f"clinic+{d}@example.com")


@pytest.mark.parametrize("said,digits", [
    ("zero three one four, two nine five, nine three five eight", "03142959358"),
    ("0314 2959358", "03142959358"),
    ("+92 314-2959358", "923142959358"),
    ("میرا نمبر صفر تین ایک چار ہے", "0314"),            # Urdu script words
    ("मेरा नंबर शून्य तीन एक चार", "0314"),              # spoken Urdu as Hindi-script transcript
    ("۰۳۱۴ ۲۹۵", "0314295"),                             # Urdu numerals
    ("double five six", "556"),
    ("I want a cleaning tomorrow", ""),
])
def test_digits_heard(said, digits):
    assert digits_heard(said) == digits


def test_unheard_number_refused_everywhere():
    desk = fresh_desk()
    desk.note_user_text("I want a cleaning tomorrow at 4")
    with pytest.raises(BookingRefused, match="NOT_HEARD"):
        desk.phone_readback("0340 7123456")


async def test_review_and_book_refuse_unheard_phone(day):
    desk = fresh_desk(FakeCal([slot(day, "16:00")]))
    desk.note_user_text("cleaning tomorrow at four, I'm Umair")
    d = dict(service="Cleaning", date=day.isoformat(), time="16:00", name="Umair", phone="0340 7123456")
    with pytest.raises(BookingRefused, match="NOT_HEARD"):
        await desk.review(**d)
    with pytest.raises(BookingRefused, match="NOT_HEARD"):
        await desk.find_bookings("0340 7123456")


def test_number_split_across_turns_is_heard():
    desk = fresh_desk()
    desk.note_user_text("zero three one four")
    desk.note_user_text("two nine five, nine three five eight")
    assert desk.phone_readback("03142959358")      # no exception: the caller said it in two parts


def test_hindi_script_number_is_heard():
    desk = fresh_desk()
    desk.note_user_text("शून्य तीन एक चार दो नौ पाँच नौ तीन पाँच आठ")
    assert desk.phone_readback("0314 2959358")


async def _speak(chunks, heard):
    async def gen():
        for c in chunks:
            yield c
    return "".join([c async for c in agent._no_invented_numbers(gen(), lambda: heard)])


async def test_output_guard_drops_invented_number():
    out = await _speak(["Thanks! Your number is 0", "340 71", "23 456. Shall I book?"], heard="")
    assert "0340" not in out and "123" not in out
    assert out.startswith("Thanks! Your number is") and "phone number" in out


async def test_output_guard_keeps_heard_number_and_times():
    heard = digits_heard("0314 2959358")
    out = await _speak(["That is 0 3 1 4, 2 9 5, ", "9 3 5 8. Is that right?"], heard=heard)
    assert out == "That is 0 3 1 4, 2 9 5, 9 3 5 8. Is that right?"
    out = await _speak(["Tomorrow at 4:00 PM, on 2030-01-02, is free."], heard="")
    assert out == "Tomorrow at 4:00 PM, on 2030-01-02, is free."


async def test_output_guard_urdu_reply_asks_in_urdu():
    out = await _speak(["آپ کا نمبر ", "03407123456", " ہے"], heard="")
    assert "0340" not in out and out.endswith("آپ کا فون نمبر کیا ہے؟")
