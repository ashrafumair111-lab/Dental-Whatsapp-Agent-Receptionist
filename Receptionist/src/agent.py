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
from datetime import timedelta

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import (Agent, AgentServer, AgentSession, JobProcess, RunContext, TurnHandlingOptions,
                            function_tool, inference, room_io)
from livekit.agents import llm as llm_mod
from livekit.agents.beta.tools import EndCallTool
from livekit.agents.llm.tool_context import ToolError
from livekit.plugins import ai_coustics, openai, silero

from booking import BookingDesk, BookingRefused
from cal_tools import Cal, now, spell_email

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

NEW BOOKING: when everything is known, call review_booking (again after any change), then summarize
service, day and time in one sentence and ask whether to book. Only after the caller agrees, call
book_appointment once with the same details. Say "booked" only when it returns BOOKED.

RESCHEDULE (move an existing appointment): ask for the phone number it was booked with (skip if
known), call find_booking, then get the new day/time, check_availability, call review_reschedule
with the booking ref (B1...) and ask the caller to confirm. Only after they agree, call
reschedule_appointment once. Say it's moved only when it returns MOVED. Never create a new booking
to "move" one. If nothing is found, say the clinic team will call them to help.

Tool codes: NOT_AVAILABLE -> offer two other times. AUTH_ERROR, SYSTEM_DOWN, INVALID -> nothing was
booked or changed; the clinic team will call back. UNCONFIRMED -> say plainly you couldn't confirm it
went through; the team will call to confirm; never retry. MISSING, INVALID_PHONE, EMAIL_NOT_CONFIRMED
-> ask only for that detail. Never read out internal ids. Always keep the caller's details.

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


class Assistant(Agent):
    def __init__(self, cal: Cal | None = None) -> None:
        end_call = EndCallTool()
        super().__init__(instructions=instructions(), tools=[*end_call.tools])
        self.cal = cal or Cal()
        self.desk = BookingDesk(self.cal, fallback_email=_fallback_email)
        self._tts_lang = "ur"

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
        add_another: bool = False,
    ) -> str:
        """Validate the complete details and hold them for the caller's confirmation. Call when service,
        date (YYYY-MM-DD), time (24h HH:MM), full name and phone are known. email only if read back and
        confirmed. Call again if any detail changes. add_another=true only if the caller, already booked
        in this call, clearly wants an additional separate appointment."""
        try:
            async with ctx.with_filler("ایک لمحہ۔", delay=1.2):
                return await self.desk.review(service, date, time, name, phone, email, add_another)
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
        chat_ctx = trim_history(chat_ctx, MAX_HISTORY_TURNS, self.desk.facts())
        stream = Agent.default.llm_node(self, chat_ctx, tools, model_settings)
        if asyncio.iscoroutine(stream):
            stream = await stream
        async for item in _one_question_only(stream):
            yield item

    async def tts_node(self, text, model_settings):
        # One Urdu voice speaks both languages; tell the TTS which language each reply is in so
        # English replies get English pronunciation. The language rides on every text packet.
        tts = getattr(self.session, "tts", None)
        head: list[str] = []
        lang = None
        async for chunk in text:
            head.append(chunk)
            lang = reply_language("".join(head))
            if lang:
                break
        if lang and tts is not None and hasattr(tts, "update_options") and lang != self._tts_lang:
            tts.update_options(language=lang)
            self._tts_lang = lang

        async def replay():
            for c in head:
                yield c
            async for c in text:
                yield c

        async for frame in Agent.default.tts_node(self, replay(), model_settings):
            yield frame

    # ----------------------------- lifecycle ------------------------------ #
    def _on_item(self, ev) -> None:
        if getattr(ev.item, "role", None) == "user":
            self.desk.note_user_message()

    async def on_enter(self) -> None:
        self.session.on("conversation_item_added", self._on_item)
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
    """LLM chain, cheapest first: [self-hosted CUSTOM_LLM_*] -> Groq LLM_MODEL -> LiveKit Inference.

    Groq is free but rate-limited (its 429s are what made calls go silent); LiveKit Inference is
    reliable but spends credits. So Groq answers while it can and Inference only takes over when
    Groq refuses. INFERENCE_LLM_MODEL=none drops Inference; LLM_ORDER=inference puts it first.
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
    chain += (lk + groq) if os.environ.get("LLM_ORDER", "groq").strip().lower() == "inference" else (groq + lk)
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


def _turn_handling() -> TurnHandlingOptions:
    kwargs = dict(
        turn_detection="vad",
        # The EOU timer runs from the end of speech, so the floor is max(VAD silence 0.8s, min_delay).
        # min_delay 1.0 added 0.2s on top of the VAD's own 0.8s; dynamic mode still learns longer
        # pauses (email spelling) per caller, capped at 3.0s instead of 4.0s.
        endpointing={"mode": "dynamic", "min_delay": 0.8, "max_delay": 3.0},
        interruption={
            "enabled": True,
            "mode": "adaptive",
            "min_duration": 0.5,
            "min_words": 1,
            "false_interruption_timeout": 1.5,
        },
    )
    # Preemptive generation starts an LLM request on every final transcript, and again whenever the
    # transcript changes: up to 2x the requests. Off by default to save credits and Groq quota.
    on = os.environ.get("PREEMPTIVE_GENERATION", "off").lower() in ("on", "1", "true")
    return TurnHandlingOptions(
        **kwargs,
        preemptive_generation={"enabled": on, "preemptive_tts": False, "max_speech_duration": 10.0},
    )


# Danish (Cartesia): native Urdu male voice, the lowest-pitched (~111 Hz) of Cartesia's Urdu male
# voices; it also speaks English. Measured on 2026-12-05 against Aryan/Imran/Farhan/Junaid/Saqib.
DEFAULT_VOICE = "66d882f5-3076-4b4c-a30f-e1db8b01ed6b"


def _build_stt():
    # nova-3 "multi": English transcribed exactly (digits too); Urdu comes back in Hindi script,
    # which the LLM reads as Urdu. nova-3 "ur" garbled English speech in testing.
    return inference.STT(model=os.environ.get("STT_INFERENCE_MODEL", "deepgram/nova-3"),
                         language=os.environ.get("STT_INFERENCE_LANGUAGE", "multi"))


def _build_tts():
    return inference.TTS(model=os.environ.get("TTS_INFERENCE_MODEL", "cartesia/sonic-3.6"),
                         voice=os.environ.get("TTS_VOICE", DEFAULT_VOICE), language="ur")


server = AgentServer(setup_fnc=_prewarm)


@server.rtc_session(agent_name="MetaByte Solutions Receptionist")
async def my_agent(ctx: agents.JobContext):
    audio_input = room_io.AudioInputOptions()
    if os.environ.get("NOISE_CANCELLATION", "on").lower() not in {"off", "none", "false"}:
        audio_input.noise_cancellation = ai_coustics.audio_enhancement(
            model=ai_coustics.EnhancerModel.QUAIL_VF_S
        )

    session = AgentSession(
        stt=_build_stt(),
        llm=_build_llm(),
        tts=_build_tts(),
        vad=ctx.proc.userdata["vad"],
        turn_handling=_turn_handling(),
    )

    # Debug logs: see exactly what the agent hears and says.
    @session.on("user_input_transcribed")
    def _heard(ev):
        if getattr(ev, "is_final", False):
            logger.info("HEARD: %s", ev.transcript)

    @session.on("conversation_item_added")
    def _item(ev):
        item = ev.item
        logger.info("%s: %s", getattr(item, "role", "?"), getattr(item, "text_content", ""))
        # Per-turn latency from the SDK's MetricsReport, so real calls can be measured.
        m = getattr(item, "metrics", None) or {}
        keys = ("transcription_delay", "end_of_turn_delay", "llm_node_ttft", "tts_node_ttfb", "e2e_latency")
        parts = {k: round(m[k], 3) for k in keys if isinstance(m.get(k), (int, float))}
        if parts:
            logger.info("LATENCY %s %s", getattr(item, "role", "?"), parts)

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_options=room_io.RoomOptions(audio_input=audio_input),
    )


if __name__ == "__main__":
    agents.cli.run_app(server)