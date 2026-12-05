"""OPTIONAL real-model behavioral tests (Groq LLM, text mode, Cal.com faked in memory).

Run:  RUN_LLM_TESTS=1 .venv/Scripts/python.exe -m pytest tests/test_agent_llm.py -v

These prove the real model completes the flow from ordinary caller phrasing, through the
real AgentSession and the agent's real tools; only Cal.com HTTP is replaced by FakeCal, so
no real appointment can be created. They are model-dependent and can vary run to run.
They do NOT exercise audio: STT, TTS, endpointing and barge-in need a voice session.
"""

from __future__ import annotations

import os
from datetime import timedelta

import pytest
from dotenv import dotenv_values

from cal_tools import CalError, now
from conftest import FakeCal, future_day, slot

pytestmark = pytest.mark.skipif(os.environ.get("RUN_LLM_TESTS") != "1", reason="set RUN_LLM_TESTS=1")

# Only the model key is taken from .env.local; Cal.com stays fake (conftest).
for _k in ("GROQ_API_KEY", "LLM_MODEL", "LLM_FALLBACK_MODEL"):
    _v = dotenv_values(os.path.join(os.path.dirname(__file__), "..", ".env.local")).get(_k)
    if _v and not os.environ.get(_k):
        os.environ[_k] = _v

import agent  # noqa: E402
from livekit.agents import AgentSession  # noqa: E402

TOMORROW = future_day(1)
TOMORROW_NAME = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][TOMORROW.weekday()]
FREE = [slot(TOMORROW, h) for h in ("10:00", "15:00", "16:00", "16:30", "17:00")]


def calls(result, name):
    return [e.item for e in result.events if e.type == "function_call" and e.item.name == name]


def reply_text(result) -> str:
    return " ".join(e.item.text_content or "" for e in result.events if e.type == "message")


# Groq free tier allows ~8k tokens/min per model; pace turns so tests measure behavior, not 429s.
PACE = float(os.environ.get("LLM_TEST_PACE", "15"))


def judge_llm():
    from livekit.plugins import openai
    return openai.LLM(model="openai/gpt-oss-20b", api_key=os.environ.get("GROQ_API_KEY"),
                      base_url="https://api.groq.com/openai/v1", reasoning_effort="low",
                      max_completion_tokens=300)


async def start(cal):
    import asyncio
    await asyncio.sleep(PACE)
    llm = judge_llm()            # judge runs on a separate rate-limit bucket from the agent
    session = AgentSession(llm=agent._build_llm())
    a = agent.Assistant(cal=cal)
    await session.start(a)
    return session, a, llm


async def drive(session, turns):
    import asyncio
    results = []
    for t in turns:
        results.append(await session.run(user_input=t))
        await asyncio.sleep(PACE)
    return results


# 1. service/date/time in one sentence -> availability checked, asks for the NAME next
async def test_one_sentence_intake():
    cal = FakeCal(FREE)
    session, a, llm = await start(cal)
    async with session:
        r = await session.run(user_input="Hi, I'd like a cleaning tomorrow at 4 PM.")
        chk = calls(r, "check_availability")
        assert chk, "should check availability"
        assert TOMORROW.isoformat() in chk[0].arguments and "16:00" in chk[0].arguments
        await r.expect[-1].is_message(role="assistant").judge(
            llm, intent="Confirms the requested time is available and asks for the caller's name. "
                        "Does not ask again for the service, day or time.")


# 2/3/5/12. details across turns, short "yes" answers, phone confirmed once, booked exactly once
async def test_multi_turn_booking_books_once():
    cal = FakeCal(FREE)
    session, a, llm = await start(cal)
    async with session:
        await drive(session, [
            "Hello, I need to book a checkup.",
            "Tomorrow, at 3 in the afternoon.",
            "Umair Ashraf.",
            "zero three one four, two nine five, nine three five eight",
        ])
        await drive(session, ["Yes, that's right.", "I don't have an email."])
        if a.desk.status != "reviewed":
            await drive(session, ["Yes."])
        assert a.desk.status == "reviewed", f"expected a review, got {a.desk.status}"
        assert cal.book_calls == [], "must not book before the caller agrees to the summary"
        r = await session.run(user_input="Yes, please book it.")
        assert calls(r, "book_appointment")
        assert len(cal.book_calls) == 1
        start_dt, name, email, phone, service = cal.book_calls[0]
        assert start_dt == slot(TOMORROW, "15:00") and phone == "+923142959358"
        assert "umair" in name.lower() and "checkup" in service.lower().replace("-", "").replace(" ", "")
        await r.expect[-1].is_message(role="assistant").judge(
            llm, intent=f"Confirms the appointment is booked for tomorrow ({TOMORROW_NAME}) at 3 PM.")
        r2 = await session.run(user_input="Yes.")
        assert len(cal.book_calls) == 1, "a repeated yes must not create a second booking"
        assert not calls(r2, "review_booking")


async def _to_summary(session, a):
    await drive(session, [
        "I want a filling tomorrow at 4 PM. My name is Sara Khan.",
        "My number is 0300 1234567.",
        "Yes, correct. No email.",
    ])
    if a.desk.status != "reviewed":
        await drive(session, ["Yes."])
    assert a.desk.status == "reviewed"


# 6. correction after the summary -> re-reviewed with the new time, nothing booked yet
async def test_time_correction_after_summary():
    cal = FakeCal(FREE)
    session, a, llm = await start(cal)
    async with session:
        await _to_summary(session, a)
        r = await session.run(user_input="Actually, can we make it 5 PM instead?")
        assert cal.book_calls == []
        assert a.desk.draft is not None and a.desk.draft.start == slot(TOMORROW, "17:00"), \
            "the review should now hold 5 PM"
        # The model may try book_appointment with the new time; code must refuse it (CHANGED).


# 7. unrelated question mid-intake, then resume without restarting
async def test_unrelated_question_then_resume():
    cal = FakeCal(FREE)
    session, a, llm = await start(cal)
    async with session:
        await drive(session, ["I'd like a cleaning tomorrow at 4 PM."])
        r = await session.run(user_input="Oh, by the way, do you do teeth whitening?")
        await r.expect[-1].is_message(role="assistant").judge(
            llm, intent="Responds to the whitening question without inventing services or prices (saying it "
                        "doesn't know or that the team will confirm is fine) and asks the caller for their name. "
                        "It does not ask again for the service, day or time.")


# 8. long conversation keeps early intake details
async def test_long_conversation_retains_details():
    cal = FakeCal(FREE)
    session, a, llm = await start(cal)
    async with session:
        await drive(session, [
            "I want a cleaning tomorrow at 4 PM. I'm Umair Ashraf, my number is 0314 2959358.",
            "Yes, that number is right.",
        ])
        import asyncio
        for q in ["Wait, before that, is parking available?", "And how long does a visit take?",
                  "Do I need to bring anything?", "Can my brother come with me?",
                  "Is it okay if I'm a few minutes late?", "Okay thanks."]:
            await session.run(user_input=q)
            await asyncio.sleep(PACE)
        if a.desk.status != "reviewed":
            await drive(session, ["Okay, no email. Let's go ahead with the booking."])
        assert a.desk.draft is not None, "should have reviewed using details from the start of the call"
        d = a.desk.draft
        assert d.phone == "+923142959358" and "umair" in d.name.lower() and d.start == slot(TOMORROW, "16:00")


# 10. expired credentials -> honest failure
async def test_auth_failure_is_reported_honestly():
    cal = FakeCal(FREE, book_error=CalError("auth", "Your api key is expired"))
    session, a, llm = await start(cal)
    async with session:
        await _to_summary(session, a)
        r = await session.run(user_input="Yes, book it.")
        assert a.desk.booking_uid is None
        await r.expect[-1].is_message(role="assistant").judge(
            llm, intent="Says the appointment could NOT be booked right now and that the clinic team will "
                        "follow up. Does not say it is booked.")


# 11. timeout -> unconfirmed, never retried even when the caller asks
async def test_timeout_is_not_retried():
    cal = FakeCal(FREE, book_error=CalError("unconfirmed", "ReadTimeout"))
    session, a, llm = await start(cal)
    async with session:
        await _to_summary(session, a)
        r = await session.run(user_input="Yes, go ahead.")
        await r.expect[-1].is_message(role="assistant").judge(
            llm, intent="Says it could not confirm whether the booking went through and the team will confirm. "
                        "Does not say it is booked.")
        await session.run(user_input="Can you just try again?")
        assert len(cal.book_calls) == 1


# 9. slow availability lookup still produces a correct answer
async def test_slow_availability():
    cal = FakeCal(FREE, slots_delay=2.5)
    session, a, llm = await start(cal)
    async with session:
        r = await session.run(user_input="Is tomorrow at 4 PM free for a cleaning?")
        assert calls(r, "check_availability")
        assert "available" in reply_text(r).lower() or "free" in reply_text(r).lower()
        assert cal.book_calls == []


# after a completed booking, "make it 5 instead" must not silently create a second booking
async def test_change_after_booking_does_not_double_book():
    cal = FakeCal(FREE)
    session, a, llm = await start(cal)
    async with session:
        await _to_summary(session, a)
        await drive(session, ["Yes, book it."])
        assert len(cal.book_calls) == 1
        r = await session.run(user_input="Actually, can we make it 5 PM instead?")
        assert len(cal.book_calls) == 1
        await r.expect[-1].is_message(role="assistant").judge(
            llm, intent="Does not claim the appointment was already moved or that a new one was booked. Asks the "
                        "caller to confirm moving it to 5 PM (or asks whether they want an additional appointment).")
        assert not cal.move_calls, "a move needs the caller's yes first"
