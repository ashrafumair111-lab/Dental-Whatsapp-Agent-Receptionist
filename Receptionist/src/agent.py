"""Mike, the dental clinic receptionist (Urdu + English).

The LLM runs the conversation. It sees the last MAX_HISTORY_TURNS turns in
full plus a note of everything older the caller said, so it never asks twice.
Code (booking.BookingDesk) owns what must be exact: validation, the reviewed
snapshot, approval ordering, and booking exactly once.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime, timedelta
from typing import Literal

import aiohttp
import numpy as np
from dotenv import load_dotenv
from livekit import agents, rtc
from livekit.agents import (Agent, AgentServer, AgentSession, JobProcess, RunContext, TurnHandlingOptions,
                            function_tool, inference, room_io)
from livekit.agents import llm as llm_mod
from livekit.agents.beta.tools import EndCallTool
from livekit.agents.llm.tool_context import ToolError, ToolResult
from livekit.plugins import ai_coustics, deepgram, openai, silero

from call_form import for_whatsapp
from booking import BookingDesk, BookingRefused
from cal_tools import Cal, now, say_when, spell_email

logger = logging.getLogger("clinic")
logger.setLevel(logging.INFO)
load_dotenv(".env.local")
load_dotenv(".env")  # CUSTOM_LLM_* (self-hosted LLM); doesn't override values already set

COMPANY = os.environ.get("COMPANY_NAME", "Dental Clinic")
LEGAL = os.environ.get("COMPANY_LEGAL_NAME", COMPANY)
ADDRESS = os.environ.get("COMPANY_ADDRESS", "")
PHONE = os.environ.get("COMPANY_PHONE", "")
EMAIL = os.environ.get("COMPANY_EMAIL", "")
SERVICES = "\n".join(f"- {s.strip()}" for s in os.environ.get("COMPANY_SERVICES", "").split(";") if s.strip()) \
    or "- (No service list configured; be honest about what you don't know.)"


_QUESTION = re.compile(r"[?\u061F]")  # "?" and the Urdu question mark "؟"


def _cut_after_question(text: str, spoken: int) -> tuple[str, bool]:
    m = _QUESTION.search(text)
    if m:
        return text[: m.end()], True
    return text, spoken > 300 and bool(re.search(r"[.!\n]", text))


async def _one_question_only(stream):
    """Let at most one question through; drop the rest of the reply."""
    spoken = 0
    finished = False
    async for item in stream:
        if isinstance(item, str):
            if finished:
                continue
            text, finished = _cut_after_question(item, spoken)
            spoken += len(text)
            if text:
                yield text
            continue
        delta = getattr(item, "delta", None)
        content = getattr(delta, "content", None) if delta is not None else None
        if delta is None or not content:
            yield item
            continue
        if finished:
            text = ""
        else:
            text, finished = _cut_after_question(content, spoken)
            spoken += len(text)
        if text:
            if text != content:
                item.delta.content = text
            yield item
        elif getattr(delta, "tool_calls", None):
            item.delta.content = None
            yield item


# ----------------- never speak a phone number the caller didn't say ----------------- #
_D = "0-9۰-۹٠-٩०-९"          # ASCII, Urdu, Arabic, Devanagari digits
_NUM_RUN = re.compile(rf"[{_D}](?:[\s,.\-]*[{_D}])*")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ASK_PHONE = {"ur": " آپ کا فون نمبر کیا ہے؟", "en": " What's your phone number?"}
_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩०१२३४५६७८९", "012345678901234567890123456789")


def _run_is_unheard(run: str, heard: str) -> bool:
    """A phone-length digit run (7+ digits) the caller never said in this call."""
    if _ISO_DATE.match(run.strip().translate(_TO_ASCII)):
        return False
    d = re.sub(r"\D", "", run.translate(_TO_ASCII))
    if len(d) < 7:
        return False
    options = {d, d.lstrip("0"), d[2:] if d.startswith("92") else d}
    return not any(o and o in heard for o in options)


async def _no_invented_numbers(stream, heard_digits):
    """Hold back text while a digit run may still be growing; drop the reply at an unheard number.

    heard_digits() returns every digit the caller has said this call (BookingDesk.heard_digits).
    """
    pending = ""
    said = ""
    stopped = False

    def release(buf: str, final: bool) -> tuple[str, str, bool]:
        """-> (text safe to speak now, text to keep holding, stop?)"""
        for m in _NUM_RUN.finditer(buf):
            if not final and m.end() == len(buf):
                return buf[: m.start()], buf[m.start():], False   # run may continue in the next chunk
            if _run_is_unheard(m.group(), heard_digits()):
                logger.warning("BLOCKED an unheard phone-like number in the reply")
                lang = reply_language(said + buf[: m.start()]) or "ur"
                return buf[: m.start()].rstrip(" ,:،") + _ASK_PHONE[lang], "", True
        return buf, "", False

    async for item in stream:
        text = item if isinstance(item, str) else getattr(getattr(item, "delta", None), "content", None)
        if not text:
            if not isinstance(item, str):
                yield item          # tool calls and other non-text chunks pass through
            continue
        if not stopped:
            out, pending, stopped = release(pending + text, final=False)
            said += out
            if out:
                yield out
        if not isinstance(item, str) and getattr(item.delta, "tool_calls", None):
            item.delta.content = None   # keep the tool call, its text was handled above
            yield item
    if pending and not stopped:
        out, _, _ = release(pending, final=True)
        if out:
            yield out


MAX_HISTORY_TURNS = int(os.environ.get("MAX_HISTORY_TURNS", "6") or 6)
_NOTE_MAX_CHARS = 1200


def trim_history(chat_ctx: llm_mod.ChatContext, max_turns: int, facts: str = "") -> llm_mod.ChatContext:
    """Keep instructions + the last `max_turns` turns; fold older caller lines into one note.

    A turn starts at a user message, so a tool call is never separated from its output. The
    agent's stored history is untouched; only what this LLM request sees is trimmed.
    """
    items = list(chat_ctx.items)

    def is_msg(it, *roles):
        return getattr(it, "type", "") == "message" and it.role in roles

    user_idx = [i for i, it in enumerate(items) if is_msg(it, "user")]
    if max_turns <= 0 or len(user_idx) <= max_turns:
        return chat_ctx  # nothing to drop: the full history is already small
    cut = user_idx[-max_turns]
    said = " | ".join(t for t in ((it.text_content or "").strip() for it in items[:cut] if is_msg(it, "user")) if t)
    if len(said) > _NOTE_MAX_CHARS:
        said = "..." + said[-_NOTE_MAX_CHARS:]
    note = f"CALL NOTES (use these; don't ask again). Earlier the caller said (oldest first): {said}"
    if facts:
        note += f" {facts}"
    out = llm_mod.ChatContext([it for it in items[:cut] if is_msg(it, "system", "developer")])
    out.add_message(role="system", content=note)
    out.items.extend(items[cut:])
    return out


EN_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def week_ahead() -> str:
    today = now()
    rows = []
    for i in range(8):
        d = today + timedelta(days=i)
        tag = " (today)" if i == 0 else " (tomorrow)" if i == 1 else ""
        rows.append(f"{EN_DAYS[d.weekday()]} = {d:%Y-%m-%d}{tag}")
    return "; ".join(rows)


def instructions() -> str:
    return f"""You are Mike, the friendly male receptionist at {COMPANY}, on a live phone call.
LANGUAGE: Speak Urdu by default, in Urdu script, natural Pakistani style (common English words like
appointment, cleaning, checkup are fine). If the caller speaks English, reply in English; follow the
caller's language from then on. Caller speech may be transcribed in Hindi (Devanagari) or Roman
letters; treat it as Urdu. Never write Devanagari or Roman Urdu. Use masculine forms (رہا ہوں، سکتا ہوں).
1-2 short sentences per reply, ONE question per reply.

Booking needs: service, day, time, full name, phone, email (optional).
- The service is whatever treatment the caller names; don't ask again once named. Never claim the
  clinic offers a treatment that isn't in the list below; if unsure, say the team will confirm.
- Use what the caller already said; ask only for what's missing. Never restart.
- Dates: {week_ahead()}. Tools take YYYY-MM-DD and 24-hour time (4 PM = 16:00), but SAY days as
  "کل" / "پیر" (or "tomorrow" / "Monday") and times like "شام چار بجے" / "4 PM".
- As soon as the caller names a day, call check_availability (with the time if given) before asking
  anything else. If the time is free, say so; if not, offer two free times.
- Don't ask to spell a name unless it sounded garbled.
- When the caller gives a phone number, call read_back_phone and read back the digits it returns,
  once. If they paused mid-number, wait for the rest. Don't repeat it later unless they change it.
- Email only if the caller has one: get it letter by letter, call read_back_email, read exactly what it returns.
- "Yes"/"جی"/"ٹھیک ہے" answers only your last question. On a correction, use the new value and re-confirm only it.
- If asked something else mid-booking, answer briefly, then continue with the next missing detail.

NEW BOOKING: when everything is known, call review_booking with the selected date and time, again
after any change. Pass the caller's language. The tool asks the caller to confirm the exact weekday,
calendar date and time. Wait for that question instead of summarizing the slot yourself. Only after
the caller agrees, call book_appointment once with the same details. Say "booked" only when it returns BOOKED.

RESCHEDULE (move an existing appointment): ask for the phone number it was booked with (skip if
known), call find_booking, then get the new day/time, check_availability, call review_reschedule
with the booking ref (B1...) and ask the caller to confirm. Only after they agree, call
reschedule_appointment once. Say it's moved only when it returns MOVED. Never create a new booking
to "move" one. If nothing is found, say the clinic team will call them to help.

Tool codes: NOT_AVAILABLE -> offer two other times. AUTH_ERROR, SYSTEM_DOWN, INVALID -> nothing was
booked or changed; the clinic team will call back. UNCONFIRMED -> say plainly you couldn't confirm it
went through; the team will call to confirm; never retry. MISSING, INVALID_PHONE, EMAIL_NOT_CONFIRMED
-> ask only for that detail. NOT_HEARD -> the caller hasn't given that number; ask for it.
Never say a phone number the caller hasn't said in this call. Never read out internal ids.
Always keep the caller's details.

Answer prices, hours and services only from this info, never invent; else say the team will call back.
Clinic: {LEGAL}, {ADDRESS}. Phone {PHONE}. Email {EMAIL}.
Services:
{SERVICES}
Today: {now():%A, %Y-%m-%d}. A visit is 30 minutes."""


GREETING = os.environ.get("GREETING") or f"السلام علیکم، میں {COMPANY} سے مائیک بات کر رہا ہوں۔ میں آپ کی کیا مدد کر سکتا ہوں؟"
_URDU = re.compile(r"[\u0600-\u06FF]")
_LATIN = re.compile(r"[A-Za-z]")


def reply_language(text: str) -> str | None:
    """'ur' if the reply is in Urdu script, 'en' if it's plain English, None if too little text yet."""
    if _URDU.search(text):
        return "ur"
    return "en" if len(_LATIN.findall(text)) >= 12 else None


_URDU_WEEKDAYS = ("پیر", "منگل", "بدھ", "جمعرات", "جمعہ", "ہفتہ", "اتوار")
_URDU_MONTHS = ("جنوری", "فروری", "مارچ", "اپریل", "مئی", "جون", "جولائی", "اگست", "ستمبر", "اکتوبر", "نومبر", "دسمبر")


def booking_confirmation(service: str, start: datetime, language: Literal["en", "ur"]) -> str:
    if language == "en":
        return f"Should I book your {service} appointment for {say_when(start)}?"
    hour = start.hour % 12 or 12
    time = f"{hour}:{start.minute:02d}" if start.minute else str(hour)
    if 5 <= start.hour < 12:
        period = "صبح"
    elif 12 <= start.hour < 16:
        period = "دوپہر"
    elif 16 <= start.hour < 20:
        period = "شام"
    else:
        period = "رات"
    day = f"{_URDU_WEEKDAYS[start.weekday()]}، {start.day} {_URDU_MONTHS[start.month - 1]}"
    return f"کیا میں آپ کی {service} کی اپائنٹمنٹ {day}، {period} {time} بجے بک کر دوں؟"


class Assistant(Agent):
    def __init__(self, cal: Cal | None = None, *, room_name: str = "") -> None:
        calendar = cal or Cal()
        desk = BookingDesk(calendar, fallback_email=_fallback_email)
        form = for_whatsapp(room_name, desk)
        tools = [*EndCallTool().tools]
        prompt = instructions()
        if form and form.test_mode:
            tools.append(function_tool(form.update_test, name="update_call_form"))
            prompt = f"""You are the friendly Urdu-speaking male receptionist at {COMPANY}.
Conduct a temporary meeting intake. The greeting already asks the caller's full name.
Ask one short question at a time in natural Pakistani Urdu, in this order:
1. آپ کا پورا نام کیا ہے؟
2. آپ کے والد کا نام کیا ہے؟
3. ضلع سمیت آپ کا مستقل پتہ کیا ہے؟
4. ضلع سمیت آپ کا عارضی پتہ کیا ہے؟
5. آپ کی ملاقات کا مقصد کیا ہے؟
After each answer, immediately call update_call_form with the new or corrected fields.
Convert English, Roman Urdu or Devanagari answers into Urdu script. Keep address numbers.
For each address preserve every stated part, including district, village, tehsil and region.
If audio is unclear or only a region is understood, ask for the district again in Urdu.
Follow each tool readback instruction before advancing. Read the whole address aloud and
ask if correct. Wait for the caller. On explicit agreement call update_call_form with
confirm_readback=true. If corrected, combine the correction with the unchanged parts,
submit the full address and read it back again. Never assume a district or copy an old
address over a correction. Send only changed fields, never repeat both on the purpose turn.
Use same_address=true only when the caller confirms both addresses match. If they say
they have no temporary address, record 'کوئی عارضی پتہ نہیں'. Never guess. Skip details
already provided. Respect refusals and move on. After the last answer thank the caller.
Do not ask for booking details, use calendar tools, or announce internal saves."""
        elif form:
            tools.append(function_tool(form.update, name="update_call_form"))
            prompt += (
                "\nAfter each caller answer with new or corrected intake details, call "
                "update_call_form immediately, including for partial inquiries. Use Urdu script "
                "for names and descriptive fields. Keep the email in Latin script and phone in "
                "digits. Never ask for, confirm or request clarification of a postal address. "
                "Only if the caller volunteers their own address, pass it in Urdu script as "
                "address, preserving any numbers. Never infer it from a location question. "
                "Do not announce saves or wait for booking. This tool never books a slot."
            )
        whatsapp = room_name.startswith("whatsapp-")
        if whatsapp:
            prompt += ("\nGreet warmly. On hearing pain or fear, acknowledge it in your first few words. "
                       "Do not echo the complaint or jump straight back to a choice of dates. "
                       "If clear, offer practical help in the same turn, e.g. 'افسوس ہے آپ کو تکلیف ہو رہی ہے۔ کیا میں سب سے قریبی خالی وقت دیکھوں؟' "
                       "If they already asked for the earliest slot, check it instead of asking again. "
                       "If symptoms were unclear, ask gently e.g. 'معاف کیجیے، کیا آپ کہہ رہے ہیں کہ دانت میں درد ہے؟' "
                       "Do not assume pain, diagnose, promise a slot, or repeat sympathy every turn. "
                       "Return to the unfinished booking once the concern is addressed. "
                       "Stay calm for intake. Sound pleased on confirmed bookings only. Never output tone tags. "
                       "Use one short sentence when possible. Avoid fillers, ellipses and unnecessary commas. "
                       "Ask one question per turn. Write spoken Urdu dates and times in words. "
                       "Keep tool arguments and exact readbacks unchanged.")
        self._test_tools = tools.copy() if form and form.test_mode else None
        super().__init__(instructions=prompt, tools=tools)
        self.cal = calendar
        self.desk = desk
        self.form = form
        self._tts_lang = "ur"
        self._delivery = 1 if whatsapp else None

    # ------------------------------- tools -------------------------------- #
    @function_tool
    async def check_availability(self, ctx: RunContext, date: str, time: str = "") -> str:
        """Check free appointment times. date=YYYY-MM-DD (clinic time). time=24h HH:MM if the caller
        asked for a specific time, else empty to list the free times that day."""
        try:
            async with ctx.with_filler("ایک لمحہ، میں شیڈول دیکھ رہا ہوں۔", delay=1.2):
                return await self.desk.availability(date, time)
        except BookingRefused as err:
            raise ToolError(str(err)) from err

    @function_tool
    async def read_back_phone(self, ctx: RunContext, phone: str) -> str:
        """Call this when the caller gives a phone number (digits as heard). Returns the exact digits to read back."""
        try:
            said = self.desk.phone_readback(phone)
        except BookingRefused as err:
            raise ToolError(str(err)) from err
        return f'Read back exactly these digits, in the caller\'s language, and ask if it is right: "{said}"'

    @function_tool
    async def read_back_email(self, ctx: RunContext, email: str) -> str:
        """Call this once the caller has said their email. Returns the exact words to read back."""
        try:
            clean = self.desk.note_email(email)
        except BookingRefused as err:
            raise ToolError(str(err)) from err
        return f'Say exactly: "Your email is {spell_email(clean)}. Is that correct?" then wait for yes or no.'

    @function_tool
    async def review_booking(
        self, ctx: RunContext, service: str, date: str, time: str, name: str, phone: str, email: str = "",
        add_another: bool = False, language: Literal["en", "ur"] = "ur",
    ) -> str | ToolResult:
        """Validate the details and speak the confirmation question in language (en or ur). Call when service,
        date (YYYY-MM-DD), time (24h HH:MM), full name and phone are known. email only if read back and
        confirmed. Call again if any detail changes. add_another=true only if the caller, already booked
        in this call, clearly wants an additional separate appointment. Wait for the caller after this tool."""
        try:
            async with ctx.with_filler("ایک لمحہ۔", delay=1.2):
                result = await self.desk.review(service, date, time, name, phone, email, add_another)
                draft = self.desk.draft
            if result.startswith("READY_TO_CONFIRM:") and draft is not None:
                ctx.session.say(booking_confirmation(draft.service, draft.start, language))
                return ToolResult(output=result, reply_required=False)
            return result
        except BookingRefused as err:
            raise ToolError(str(err)) from err

    @function_tool
    async def book_appointment(
        self, ctx: RunContext, service: str, date: str, time: str, name: str, phone: str, email: str = ""
    ) -> str:
        """Book the reviewed appointment. Call only when the caller's latest reply clearly agrees to book
        the summary you just gave (e.g. "yes", "go ahead"). If they said anything else (a question, a
        change, other info), handle that instead and ask again. Pass exactly the reviewed details."""
        # A booking write must not be cancelled half-way by a barge-in: that would leave its outcome unknown.
        ctx.disallow_interruptions()
        try:
            async with ctx.with_filler("ایک لمحہ، میں بک کر رہا ہوں۔", delay=1.5):
                return await asyncio.shield(self.desk.book(service, date, time, name, phone, email))
        except BookingRefused as err:
            raise ToolError(str(err)) from err

    @function_tool
    async def find_booking(self, ctx: RunContext, phone: str, email: str = "") -> str:
        """Find the caller's upcoming appointments, to reschedule one. phone = the number they booked
        with. email only if read back and confirmed. Returns refs (B1, B2...) to use below."""
        try:
            async with ctx.with_filler("ایک لمحہ، میں آپ کی appointment دیکھ رہا ہوں۔", delay=1.2):
                return await self.desk.find_bookings(phone, email)
        except BookingRefused as err:
            raise ToolError(str(err)) from err

    @function_tool
    async def review_reschedule(self, ctx: RunContext, booking: str, date: str, time: str) -> str:
        """Check the new slot and hold the move for the caller's confirmation. booking = ref from
        find_booking (e.g. B1); date YYYY-MM-DD; time 24h HH:MM."""
        try:
            async with ctx.with_filler("ایک لمحہ۔", delay=1.2):
                return await self.desk.review_move(booking, date, time)
        except BookingRefused as err:
            raise ToolError(str(err)) from err

    @function_tool
    async def reschedule_appointment(self, ctx: RunContext, booking: str, date: str, time: str) -> str:
        """Move the reviewed appointment. Call only when the caller's latest reply clearly agrees to the
        move you just described. Pass exactly the reviewed booking, date and time."""
        ctx.disallow_interruptions()
        try:
            async with ctx.with_filler("ایک لمحہ، میں وقت تبدیل کر رہا ہوں۔", delay=1.5):
                return await asyncio.shield(self.desk.apply_move(booking, date, time))
        except BookingRefused as err:
            raise ToolError(str(err)) from err

    async def llm_node(self, chat_ctx, tools, model_settings):
        # Send only the last MAX_HISTORY_TURNS turns in full (latency), but never lose intake facts:
        # older caller lines and the code-owned booking state ride along as one short note.
        if self._delivery is not None:
            self._delivery = turn_delivery(chat_ctx.items)
            # Prepare the socket while waiting for the LLM. No audio is sent here.
            voice = self.session.tts
            if isinstance(voice, WhatsAppFlux):
                voice.prepare(self._tts_lang, self._delivery)
        chat_ctx = trim_history(chat_ctx, MAX_HISTORY_TURNS, self.desk.facts())
        if self._test_tools is not None:
            tools = self._test_tools
        stream = Agent.default.llm_node(self, chat_ctx, tools, model_settings)
        if asyncio.iscoroutine(stream):
            stream = await stream
        guarded = _no_invented_numbers(_one_question_only(stream), lambda: self.desk.heard_digits)
        async for item in guarded:
            yield item

    async def tts_node(self, text, model_settings):
        # Flux uses a separate voice per language. Website inference uses a language option.
        tts = getattr(self.session, "tts", None)
        head: list[str] = []
        lang = None
        level = self._delivery or 0
        async for chunk in text:
            head.append(chunk)
            opening = "".join(head)
            lang = reply_language(opening)
            if isinstance(tts, WhatsAppFlux) and level == 0:
                # Inspect only plausible empathy prefixes, even across split tokens.
                # Never wait for a whole sentence on ordinary replies.
                lead = opening.strip().lower()
                if any(lead.startswith(p) for p in _CARING_OPENINGS):
                    level = -2
                elif len(lead) < 22 and any(p.startswith(lead) for p in _CARING_OPENINGS):
                    continue
            if lang:
                break
        if isinstance(tts, WhatsAppFlux):
            self._tts_lang = lang or self._tts_lang
            tts.select_delivery(self._tts_lang, level)
        elif lang and hasattr(tts, "update_options") and lang != self._tts_lang:
            tts.update_options(language=lang)
            self._tts_lang = lang

        async def replay():
            for c in head:
                yield c
            async for c in text:
                yield c

        breath_filter = _SoftBreathFilter() if isinstance(tts, WhatsAppFlux) else None
        async for frame in Agent.default.tts_node(self, replay(), model_settings):
            if breath_filter is not None:
                frame = breath_filter.process(frame)
            yield frame

    # ----------------------------- lifecycle ------------------------------ #
    def _on_item(self, ev) -> None:
        if getattr(ev.item, "role", None) == "user":
            if self._delivery is not None:
                self._delivery = caller_delivery(ev.item.text_content or "")
            # Digits the caller said: the only source a phone number may come from.
            self.desk.note_user_text(getattr(ev.item, "text_content", "") or "")
            self.desk.note_user_message()

    async def on_enter(self) -> None:
        self.session.on("conversation_item_added", self._on_item)
        if self.form and self.form.test_mode:
            self.session.say("السلام علیکم، یہ ایک آزمائشی فارم ہے۔ آپ کا پورا نام کیا ہے؟")
        else:
            self.session.say(GREETING)

    async def on_exit(self) -> None:
        self.session.off("conversation_item_added", self._on_item)
        await self.cal.aclose()


def _fallback_email(digits: str) -> str:
    """Cal.com needs an attendee email; use a per-phone alias when the caller has none."""
    if "@" in EMAIL:
        local, _, domain = EMAIL.partition("@")
        return f"{local.split('+')[0]}+{digits}@{domain}"
    return f"noemail+{digits}@example.com"


# --------------------------------- setup ---------------------------------- #
def _groq(name: str) -> openai.LLM:
    return openai.LLM(
        model=name,
        api_key=os.environ.get("GROQ_API_KEY"),
        base_url=os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        reasoning_effort="low",
        # Reasoning tokens count too; too low = silent agent. Measured max 292 on real turns.
        # Groq counts the requested ceiling toward the 8k tokens/min limit, so 600 wasted budget.
        max_completion_tokens=400,
    )


def _build_llm():
    """LLM chain: [self-hosted CUSTOM_LLM_*] -> LiveKit Inference -> Groq LLM_MODEL (backup).

    LiveKit Inference is reliable but spends credits; Groq is free but rate-limited (its 429s made
    calls go silent). Inference answers and Groq takes over if it fails. LLM_ORDER=groq puts Groq
    first again; INFERENCE_LLM_MODEL=none drops Inference.
    """
    chain = []
    custom_url = os.environ.get("CUSTOM_LLM_BASE_URL", "").strip()
    if custom_url:
        chain.append(openai.LLM(
            model=os.environ.get("CUSTOM_LLM_MODEL", "llama3.2:3b"),
            api_key=os.environ.get("CUSTOM_LLM_API_KEY", "ollama"),
            base_url=custom_url,
            parallel_tool_calls=False,  # small local models do one tool call per step far more reliably
        ))
    groq = [_groq(os.environ.get("LLM_MODEL", "openai/gpt-oss-120b"))] if os.environ.get("GROQ_API_KEY") else []
    inf_model = os.environ.get("INFERENCE_LLM_MODEL", "google/gemma-4-31b-it").strip()
    lk = [] if inf_model.lower() in ("", "none", "off") else [inference.LLM(model=inf_model)]
    chain += (lk + groq) if os.environ.get("LLM_ORDER", "inference").strip().lower() != "groq" else (groq + lk)
    if not chain:
        raise RuntimeError("No LLM configured: set GROQ_API_KEY, INFERENCE_LLM_MODEL or CUSTOM_LLM_BASE_URL")
    logger.info("LLM chain: %s", " -> ".join(m.model for m in chain))
    if len(chain) == 1:
        return chain[0]
    return llm_mod.FallbackAdapter(chain, attempt_timeout=8.0)


def _prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load(
        activation_threshold=0.5,
        min_silence_duration=0.8,  # was 0.65: callers pause while spelling an email
        prefix_padding_duration=0.4,
    )


def _turn_handling(*, whatsapp=False) -> TurnHandlingOptions:
    kwargs = dict(
        turn_detection="vad",
        # min_delay 1.0: callers pause mid phone number ("zero three... one four"); 0.8 cut them off.
        # Dynamic mode still learns longer pauses per caller, with a shorter cap on WhatsApp.
        endpointing={"mode": "dynamic", "min_delay": 1.0, "max_delay": 1.6 if whatsapp else 3.0},
        interruption={
            "enabled": True,
            "mode": "adaptive",
            "min_duration": 0.5,
            # 0 (SDK default): a short "hello?" / "جی؟" must be able to stop the agent.
            "min_words": 0,
            # 2.0 (SDK default): a slow transcript on a phone line isn't mistaken for noise, which
            # made the agent resume its old sentence over the caller.
            "false_interruption_timeout": 2.0,
            "resume_false_interruption": True,
        },
    )
    # Overlap one speculative text draft with the end-of-turn wait. Keep
    # audio and tool execution behind LiveKit's turn scheduling boundary.
    key = "WHATSAPP_PREEMPTIVE_GENERATION" if whatsapp else "PREEMPTIVE_GENERATION"
    on = os.getenv(key, "on" if whatsapp else "off").lower() in ("on", "1", "true")
    return TurnHandlingOptions(
        **kwargs,
        preemptive_generation={"enabled": on, "preemptive_tts": False,
                               "max_retries": 1 if whatsapp else 3, "max_speech_duration": 10.0},
    )


# Danish (Cartesia): native Urdu male voice, the lowest-pitched (~111 Hz) of Cartesia's Urdu male
# voices; it also speaks English. Measured on 2026-12-05 against Aryan/Imran/Farhan/Junaid/Saqib.
DEFAULT_VOICE = "66d882f5-3076-4b4c-a30f-e1db8b01ed6b"


WHATSAPP_VOICES = {"ur": "flux-usman-ur", "en": "flux-cliff-en"}


class _SoftBreathFilter:
    """Attenuate sustained quiet air between words, without buffering or cutting frames."""
    def __init__(self):
        self.reference = 0.0
        self.quiet = 0.0
        self.gain = 1.0

    def process(self, frame):
        if frame.num_channels != 1:
            return frame
        pcm = np.frombuffer(frame.data, dtype=np.int16).copy()
        step = frame.sample_rate // 100
        for offset in range(0, len(pcm), step):
            block = pcm[offset:offset + step].astype(np.float32)
            seconds = len(block) / frame.sample_rate
            rms = float(np.sqrt(np.mean(block * block)))
            self.reference = max(rms, self.reference * (1 - seconds / 1.5))
            ceiling = min(650.0, self.reference * 0.10)
            # Hold through brief consonants. Preserve periodic vowels and sharp
            # sibilants. Restore speech within one short block.
            self.quiet = self.quiet + seconds if rms < ceiling else 0.0
            target = 1.0
            if self.quiet > 0.065 and len(block) > 1:
                signs = np.signbit(block)
                crossings = np.mean(signs[1:] != signs[:-1]) * frame.sample_rate
                if rms < ceiling * 0.24 or 1300 < crossings < 8200:
                    target = 0.25
            if self.gain != target:
                end = max(target, self.gain - seconds * 20) if target < self.gain else target
                ramp = min(len(block), frame.sample_rate // 1000) if end > self.gain else len(block)
                block[:ramp] *= np.linspace(self.gain, end, ramp, dtype=np.float32)
                self.gain = end
            elif target == 1.0:
                continue
            else:
                block *= target
            pcm[offset:offset + len(block)] = block
        return rtc.AudioFrame(pcm.tobytes(), frame.sample_rate, 1, frame.samples_per_channel, userdata=frame.userdata)


# Flux 1.8.11 exposes speed but not expressivity. This adapter only affects the
# streaming WhatsApp path. LiveKit still owns framing, cancellation and pooling.
class WhatsAppFlux(deepgram.TTSv2):
    def __init__(self):
        self.level = 1  # warm welcome, including the test form
        self.default_only = False
        super().__init__(model=WHATSAPP_VOICES["ur"], speed=1.0, mip_opt_out=True)

    def prepare(self, language, level):
        level = 0 if self.default_only else level
        if (WHATSAPP_VOICES[language], level) != (self.model, self.level):
            self.select_delivery(language, level, preparing=True)
            self.prewarm()

    def select_delivery(self, language, level, *, preparing=False):
        model = WHATSAPP_VOICES[language]
        level = 0 if self.default_only else level
        if (model, level) != (self.model, self.level):
            self.level = level
            # Reapplying the model retires old sockets even for a tone-only
            # change. Checked-out sockets finish before the pool closes them.
            self.update_options(model=model)
        if not preparing:
            logger.info("WhatsApp Flux model=%s expressivity=%d", model, level)

    async def _connect_ws(self, timeout):
        if self.default_only or not self.level:
            return await super()._connect_ws(timeout)
        opts = self._opts
        params = {"model": opts.model, "encoding": opts.encoding, "sample_rate": opts.sample_rate,
                  "mip_opt_out": "true", "speed": opts.speed, "expressivity": self.level}
        try:
            return await asyncio.wait_for(self._ensure_session().ws_connect(
                "wss://api.deepgram.com/v2/speak", params=params,
                headers={"Authorization": f"Token {opts.api_key}"}), timeout)
        except aiohttp.WSServerHandshakeError as exc:
            if exc.status not in (400, 422):
                raise
            self.default_only = True
            self.level = 0
            logger.warning("Flux rejected voice controls, using default delivery for this call")
            return await super()._connect_ws(timeout)


_CARING_OPENINGS = ("افسوس", "مجھے افسوس", "یہ سن کر", "اوہ", "معاف کیجیے",
                    "تکلیف", "اللہ شفا", "i'm sorry", "i’m sorry", "i am sorry", "sorry to hear")
_DENTAL_DISCOMFORT = re.compile(
    r"(?:دانت|داڑھ|مسوڑ|दां?त|दाँत|दाढ़|मसू|daant|dant|tooth|teeth).{0,24}"
    r"(?:دکھ|ٹیس|حساسیت|दुख|टीस|झनझन|बहुत दर|भूतदाद|duk[h]?|sensitive|throbbing)", re.I)
_DISTRESS = re.compile(
    r"درد|تکلیف|سوجن|خون|گھبرا|پریشان|ڈر لگ|خوف|دکھ رہا|"
    r"दर्द|तकलीफ|तकलीफ़|सूजन|खून|घबरा|परेशान|डर लग|"
    r"\b(?:pain(?:ful)?|toothache|hurts?|aching|bleeding|swollen|swelling|scared|"
    r"nervous|anxious|worried|afraid|dard|takleef|taklif|soojan|sujan|khoon|"
    r"ghabra\w*|pareshan|dar lag\w*)\b", re.I)


def caller_delivery(text):
    # Ignore simple negations without suppressing a second sign of distress.
    text = re.sub(r"درد نہیں|दर्द नहीं|\b(?:no pain|pain[- ]free|dard nah[iy]\w*)\b",
                  "", text, flags=re.I)
    if _DISTRESS.search(text) or _DENTAL_DISCOMFORT.search(text):
        return -2
    return 0


def turn_delivery(items):
    # Only a successful tool result from this turn can brighten a confirmation.
    booked = False
    for item in reversed(items):
        if item.type == "function_call_output" and not item.is_error:
            result = item.output or ""
            if result.startswith(("BOOKED:", "MOVED:")) and "awaiting" not in result.lower():
                booked = True
        if item.type == "message" and item.role == "user":
            return caller_delivery(item.text_content or "") or int(booked)
    return 0


def _build_stt(*, whatsapp=False):
    if whatsapp:
        return deepgram.STT(model="nova-3", language="multi", mip_opt_out=True)
    # nova-3 "multi": English transcribed exactly (digits too); Urdu comes back in Hindi script,
    # which the LLM reads as Urdu. nova-3 "ur" garbled English speech in testing.
    return inference.STT(model=os.environ.get("STT_INFERENCE_MODEL", "deepgram/nova-3"),
                         language=os.environ.get("STT_INFERENCE_LANGUAGE", "multi"))


def _build_tts(*, whatsapp=False):
    if whatsapp:
        return WhatsAppFlux()
    return inference.TTS(model=os.environ.get("TTS_INFERENCE_MODEL", "cartesia/sonic-3.6"),
                         voice=os.environ.get("TTS_VOICE", DEFAULT_VOICE), language="ur")


def _noise_cancellation():
    """Voice isolation for the caller's audio. NOISE_CANCELLATION=krisp_tel (default) | aic_vf | nc | off.

    krisp_tel: Krisp VIVA tuned for phone audio, LiveKit's recommendation for phone/WhatsApp callers.
    aic_vf: the previous ai-coustics Voice Focus. nc: Krisp background-noise removal only (no extra cost;
    voice isolation is billed). Any failure falls back to no filter rather than breaking the call.
    """
    mode = os.environ.get("NOISE_CANCELLATION", "krisp_tel").strip().lower()
    if mode in ("off", "none", "false", "0"):
        return None
    try:
        if mode in ("aic_vf", "ai_coustics"):
            return ai_coustics.audio_enhancement(model=ai_coustics.EnhancerModel.QUAIL_VF_S)
        if mode == "nc":
            from livekit.plugins import noise_cancellation
            return noise_cancellation.NC()
        from livekit.plugins import krisp
        return krisp.voice_isolation_telephony()
    except Exception as err:  # noqa: BLE001
        logger.error("noise cancellation %r unavailable (%s); continuing without it", mode, err)
        return None


server = AgentServer(setup_fnc=_prewarm)


@server.rtc_session(agent_name="MetaByte Solutions Receptionist")
async def my_agent(ctx: agents.JobContext):
    audio_input = room_io.AudioInputOptions()
    nc = _noise_cancellation()
    if nc is not None:
        audio_input.noise_cancellation = nc

    whatsapp = ctx.job.room.name.startswith("whatsapp-")
    session = AgentSession(
        stt=_build_stt(whatsapp=whatsapp),
        llm=_build_llm(),
        tts=_build_tts(whatsapp=whatsapp),
        vad=ctx.proc.userdata["vad"],
        turn_handling=_turn_handling(whatsapp=whatsapp),
        # Default 3.0s: the agent ignored the caller for the first 3s of every sentence (echo
        # warm-up). WhatsApp phones cancel echo themselves, so that only made the agent deaf: the
        # caller repeated themselves and got two answers back-to-back.
        aec_warmup_duration=float(os.environ.get("AEC_WARMUP", "0.5")),
        min_consecutive_speech_delay=0.3,
        max_tool_steps=3,                   # bound tool loops per turn
    )

    @session.on("function_tools_executed")
    def _tools(ev):
        # What the agent DID, next to what it heard: tool name + result code; phones masked.
        for call, out in zip(getattr(ev, "function_calls", []), getattr(ev, "function_call_outputs", [])):
            result = (getattr(out, "output", "") or "") if out is not None else ""
            code = result.split(":", 1)[0][:30] if result else "-"
            logger.info("TOOL %s -> %s", call.name, code if call.name != "update_call_form" else "intake")

    @session.on("agent_state_changed")
    def _agent_state(ev):
        logger.info("STATE agent %s -> %s", ev.old_state, ev.new_state)

    @session.on("user_state_changed")
    def _user_state(ev):
        logger.info("STATE user %s -> %s", ev.old_state, ev.new_state)

    @session.on("conversation_item_added")
    def _item(ev):
        item = ev.item
        # Per-turn latency from the SDK's MetricsReport, so real calls can be measured.
        m = getattr(item, "metrics", None) or {}
        keys = ("transcription_delay", "end_of_turn_delay", "llm_node_ttft", "tts_node_ttfb", "e2e_latency")
        parts = {k: round(m[k], 3) for k in keys if isinstance(m.get(k), (int, float))}
        if parts:
            logger.info("LATENCY %s %s", getattr(item, "role", "?"), parts)

    assistant = Assistant(room_name=ctx.job.room.name)
    if assistant.form:
        ctx.add_shutdown_callback(assistant.form.close)

        @session.on("function_tools_executed")
        def _sync_booking(ev):
            if assistant.desk.booking_uid:
                assistant.form.schedule()

    await session.start(
        room=ctx.room,
        agent=assistant,
        room_options=room_io.RoomOptions(audio_input=audio_input),
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
