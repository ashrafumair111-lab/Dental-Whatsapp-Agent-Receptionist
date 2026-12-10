import json
from datetime import date, datetime

import pytest
from livekit.agents import AgentSession, llm

import agent
from cal_tools import TZ
from conftest import FakeCal, slot


class ScriptedStream(llm.LLMStream):
    async def _run(self):
        self._event_ch.send_nowait(next(self._llm.replies))


class ScriptedModel(llm.LLM):
    def __init__(self, replies):
        super().__init__()
        self.replies = iter(replies)

    def chat(self, *, chat_ctx, tools, conn_options, **kwargs):
        return ScriptedStream(self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)


def reply(step, text=None, *, tool=None, **arguments):
    calls = [llm.FunctionToolCall(name=tool, arguments=json.dumps(arguments), call_id=step)] if tool else []
    return llm.ChatChunk(id=step, delta=llm.ChoiceDelta(content=text, tool_calls=calls))


@pytest.mark.parametrize(("language", "expected", "relative"), [
    ("en", "Should I book your root canal appointment for Monday, 14 December at 12:00 PM?", "tomorrow"),
    ("ur", "کیا میں آپ کی root canal کی اپائنٹمنٹ پیر، 14 دسمبر، دوپہر 12 بجے بک کر دوں؟", "کل"),
])
async def test_booking_confirmation_speaks_the_reviewed_slot(monkeypatch, language, expected, relative):
    friday = datetime(2026, 12, 11, 10, tzinfo=TZ)
    monday = date(2026, 12, 14)
    monday_noon = slot(monday, "12:00")
    monkeypatch.setattr(agent, "now", lambda: friday)
    cal = FakeCal([monday_noon])
    assistant = agent.Assistant(cal=cal)
    assistant.desk._clock = lambda: friday
    model = ScriptedModel([
        reply("1", tool="check_availability", date="2026-12-12"),
        reply("2", "There are no appointments tomorrow. What other day works?"),
        reply("3", tool="check_availability", date=monday.isoformat(), time="12:00"),
        reply("4", "Monday at noon is free. What's your name?"),
        reply("5", "What's your phone number?"),
        reply("6", "Do you have an email address?"),
        reply("7", tool="review_booking", service="root canal", date=monday.isoformat(), time="12:00",
              name="Test Caller", phone="0300 1234567", language=language),
        reply("8", "I can book you tomorrow. Should I go ahead?"),
    ])

    async with AgentSession(llm=model) as session:
        await session.start(assistant)
        await session.run(user_input="Is there a root canal appointment tomorrow?")
        await session.run(user_input="How about Monday at noon?")
        await session.run(user_input="Test Caller.")
        await session.run(user_input="My number is 0300 1234567.")
        result = await session.run(user_input="I don't have an email.")

        spoken = [event.item.text_content for event in result.events
                  if event.type == "message" and event.item.role == "assistant"]
        assert spoken == [expected]
        assert relative not in spoken[0].lower()
        assert assistant.desk.draft.start == monday_noon
        assert cal.book_calls == []
