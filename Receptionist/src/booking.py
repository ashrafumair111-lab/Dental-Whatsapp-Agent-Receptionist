"""Code-owned booking state for one call.

The LLM interprets the caller; this class owns what must be exact:
  - validation and normalization of the details (phone -> E.164, PKT date/time)
  - the reviewed snapshot the caller is asked to confirm
  - approval ordering: booking needs a *later* caller message than the review
  - exactly-once writes: no duplicate bookings from repeated "yes" or retries
  - honest outcomes: BOOKED / MOVED only with a uid from Cal.com
  - rescheduling: the caller's bookings are found read-only, referred to by short refs (B1, B2),
    and moved with the same review -> later "yes" -> exactly-once rule as a new booking
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from cal_tools import TZ, CalError, clean_email, fmt_time, normalize_phone, now, say_phone, say_when

logger = logging.getLogger("clinic")


# ----------------------- phone-number provenance ------------------------ #
# A phone number may only be used (read back, booked, looked up) if the caller actually said it.
# This is a structural check on digits, not intent classification: it blocks numbers the model
# invents or picks up from nowhere ("your number is 0340 7..." when the caller said none).
_DIGIT_WORDS = {
    # English
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Urdu script
    "صفر": "0", "زیرو": "0", "ایک": "1", "دو": "2", "تین": "3", "چار": "4", "پانچ": "5",
    "چھ": "6", "چھے": "6", "سات": "7", "آٹھ": "8", "نو": "9",
    # Hindi script (speech-to-text returns spoken Urdu in Devanagari)
    "शून्य": "0", "ज़ीरो": "0", "जीरो": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6", "छे": "6", "सात": "7", "आठ": "8", "नौ": "9",
}
_REPEAT = {"double": 2, "triple": 3, "ڈبل": 2, "डबल": 2, "ٹرپل": 3, "ट्रिपल": 3}
_NATIVE_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩०१२३४५६७८९", "012345678901234567890123456789")
# Split on spaces/punctuation only: Devanagari vowel signs are not "word" characters to \w.
_TOKEN = re.compile(r"\d+|[^\s\d.,!?;:'\"()\[\]\-–—،۔।؟/+]+", re.UNICODE)


def digits_heard(text: str) -> str:
    """All digits in a caller utterance, from numerals or digit words, in order."""
    out: list[str] = []
    repeat = 1
    for tok in _TOKEN.findall((text or "").translate(_NATIVE_DIGITS).lower()):
        if tok.isdigit():
            out.append(tok[0] * repeat + tok[1:])
            repeat = 1
        elif tok in _REPEAT:
            repeat = _REPEAT[tok]
        elif tok in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[tok] * repeat)
            repeat = 1
    return "".join(out)


def national_digits(e164: str) -> str:
    """'+923142959358' -> '3142959358' (what callers say after the leading 0 / country code)."""
    import phonenumbers
    try:
        return str(phonenumbers.parse(e164, None).national_number)
    except Exception:  # noqa: BLE001
        return e164.lstrip("+")


class BookingRefused(Exception):
    """An expected refusal; the message tells the model what to do next."""


@dataclass(frozen=True)
class Draft:
    service: str
    start: datetime
    name: str
    phone: str          # E.164
    email: str | None   # confirmed email, or None

    def same_as(self, other: "Draft") -> bool:
        return (
            self.service.casefold() == other.service.casefold()
            and self.start == other.start
            and " ".join(self.name.split()).casefold() == " ".join(other.name.split()).casefold()
            and self.phone == other.phone
            and (self.email or "") == (other.email or "")
        )


@dataclass
class Known:
    """An existing booking this call may move. `email` is the attendee email it was found under."""
    uid: str
    start: datetime
    service: str
    email: str


@dataclass(frozen=True)
class Move:
    ref: str
    uid: str
    new_start: datetime


def parse_start(date: str, time: str) -> datetime:
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):  # some models send HH:MM:SS
        try:
            return datetime.strptime(f"{date.strip()} {time.strip()}", fmt).replace(tzinfo=TZ, second=0)
        except (ValueError, AttributeError):
            continue
    raise BookingRefused("INVALID: date must be YYYY-MM-DD and time 24-hour HH:MM.")


class BookingDesk:
    def __init__(self, cal, *, fallback_email: Callable[[str], str], clock: Callable[[], datetime] = now) -> None:
        self.cal = cal
        self._fallback_email = fallback_email
        self._clock = clock
        self._lock = asyncio.Lock()

        self.user_turns = 0                 # committed caller messages (from the session event)
        self.confirmed_email: str | None = None
        self.readback_turn: int | None = None  # turn in which a phone/email read-back was asked
        self.draft: Draft | None = None
        self.review_turn: int | None = None
        self.status = "collecting"          # collecting | reviewed | booked | unconfirmed
        self.booked: Draft | None = None
        self.booking_uid: str | None = None

        self.known: dict[str, Known] = {}   # ref -> booking the caller may move
        self.move: Move | None = None       # reviewed move awaiting the caller's yes
        self.move_turn: int | None = None
        self.move_unconfirmed = False
        self.heard_digits = ""              # every digit the caller has said this call, in order

    # ------------------------------ events ------------------------------- #
    def note_user_text(self, text: str) -> None:
        self.heard_digits += digits_heard(text)

    def was_heard(self, e164: str) -> bool:
        return national_digits(e164) in self.heard_digits

    def _require_heard(self, e164: str) -> None:
        if not self.was_heard(e164):
            logger.warning("NOT_HEARD: model passed a phone the caller didn't say (…%s)", e164[-3:])
            raise BookingRefused("NOT_HEARD: the caller hasn't said this number. Don't say or guess any "
                                 "number; ask the caller for their phone number.")

    def note_user_message(self) -> None:
        self.user_turns += 1

    def facts(self) -> str:
        """Code-owned booking state, for the LLM when older history is trimmed."""
        parts = []
        if self.status == "booked" and self.booked:
            b = self.booked
            parts.append(f"BOOKED: {b.service}, {say_when(b.start)} for {b.name}, {b.phone}.")
        if self.status == "reviewed" and self.draft:
            d = self.draft
            parts.append(f"Awaiting caller's yes: {d.service}, {say_when(d.start)} for {d.name}, {d.phone}.")
        if self.status == "unconfirmed":
            parts.append("Booking UNCONFIRMED; never retry.")
        if self.confirmed_email:
            parts.append(f"Confirmed email: {self.confirmed_email}.")
        if self.known:
            parts.append("Caller's bookings: " + "; ".join(
                f"{r} = {say_when(k.start)}" for r, k in self.known.items()) + ".")
        if self.move:
            parts.append(f"Awaiting caller's yes to move {self.move.ref} to {say_when(self.move.new_start)}.")
        if self.move_unconfirmed:
            parts.append("Reschedule UNCONFIRMED; never retry.")
        return " ".join(parts)

    # ------------------------------ helpers ------------------------------ #
    async def availability(self, date: str, time: str = "") -> str:
        try:
            day = datetime.strptime(date.strip(), "%Y-%m-%d").date()
        except (ValueError, AttributeError):
            raise BookingRefused("INVALID: date must be YYYY-MM-DD.")
        free = [t for t in await self._slots(day) if t > self._clock()]
        if time.strip():
            want = parse_start(date, time)
            if want in free:
                return f"AVAILABLE: {say_when(want)} is free."
            near = sorted(sorted(free, key=lambda t: abs((t - want).total_seconds()))[:2])
            if not near:
                return f"NOT_AVAILABLE: no free times on {date}. Ask for another day."
            return f"NOT_AVAILABLE: {fmt_time(want)} is taken. Nearest free: {', '.join(fmt_time(t) for t in near)}."
        if not free:
            return f"NOT_AVAILABLE: no free times on {date}. Ask for another day."
        shown = ", ".join(fmt_time(t) for t in free[:6])
        return f"FREE on {date}: {shown}" + (f" and {len(free) - 6} more." if len(free) > 6 else ".")

    def note_email(self, raw: str) -> str:
        clean = clean_email(raw)
        if not clean:
            raise BookingRefused("INVALID: that isn't a valid email. Ask the caller to say it again letter by letter.")
        self.confirmed_email = clean
        self.readback_turn = self.user_turns
        return clean

    def phone_readback(self, raw: str) -> str:
        e164 = normalize_phone(raw)
        if not e164:
            raise BookingRefused("INVALID_PHONE: that isn't a complete phone number. Ask for it once more.")
        self._require_heard(e164)
        self.readback_turn = self.user_turns
        return say_phone(e164)

    async def _slots(self, day, fresh: bool = False):
        try:
            return await self.cal.free_slots(day, fresh=fresh)
        except CalError as err:
            raise BookingRefused(_failure_text(err.kind)) from err

    def _make_draft(self, service: str, date: str, time: str, name: str, phone: str, email: str) -> Draft:
        missing = [k for k, v in (("service", service), ("date", date), ("time", time), ("name", name),
                                  ("phone", phone)) if not (v or "").strip()]
        if missing:
            raise BookingRefused(f"MISSING: {', '.join(missing)}. Ask the caller only for that.")
        start = parse_start(date, time)
        e164 = normalize_phone(phone)
        if not e164:
            raise BookingRefused("INVALID_PHONE: that phone number isn't valid. Ask for it once more.")
        self._require_heard(e164)
        mail = None
        if (email or "").strip():
            mail = clean_email(email)
            if not mail or mail != self.confirmed_email:
                raise BookingRefused("EMAIL_NOT_CONFIRMED: call read_back_email and get the caller's yes first.")
        return Draft(service.strip(), start, " ".join(name.split()), e164, mail)

    # ------------------------------ review ------------------------------- #
    async def review(self, service: str, date: str, time: str, name: str, phone: str, email: str = "",
                     add_another: bool = False) -> str:
        async with self._lock:
            if self.status == "unconfirmed":
                raise BookingRefused(_failure_text("unconfirmed"))
            d = self._make_draft(service, date, time, name, phone, email)
            if self.booked and self.booked.same_as(d) and self.status in ("booked", "reviewed"):
                return f"ALREADY_BOOKED for {say_when(d.start)}. Don't book again."
            if self.booked and not add_another:
                # A second booking in the same call is either a reschedule or a genuinely additional
                # visit. The model decides which; code states the fact and offers both paths.
                ref = self._ref_for(self.booking_uid or "")
                return (
                    f"EXISTING_BOOKING: this caller is already booked for {self.booked.service}, "
                    f"{say_when(self.booked.start)} ({ref}). If they want to MOVE it, call review_reschedule "
                    f"with booking={ref} and the new date/time. Only if they clearly want an ADDITIONAL "
                    "separate appointment, call review_booking again with add_another=true."
                )
            if self.readback_turn is not None and self.readback_turn == self.user_turns:
                # A read-back question is pending in this same reply; only one question gets spoken, so a
                # summary now would go unheard and the caller's "yes" would answer the read-back instead.
                raise BookingRefused("WAIT_FOR_REPLY: you just read back a detail. Ask only that and wait; "
                                     "call review_booking after the caller answers.")
            await self._check_free(d.start)
            self.draft = d
            self.review_turn = self.user_turns
            self.status = "reviewed"
            return (
                f"READY_TO_CONFIRM: {d.service}, {say_when(d.start)}. "
                "Summarize service, day and time in one short sentence and ask if you should book it "
                "(don't say it's booked yet). Don't reread name, phone or email. "
                "Book only after the caller agrees in their reply."
            )

    async def _check_free(self, start: datetime) -> None:
        if start <= self._clock():
            raise BookingRefused("INVALID: that time has passed. Ask for a later time.")
        free = await self._slots(start.date())
        if start not in free:
            near = sorted(sorted(free, key=lambda t: abs((t - start).total_seconds()))[:2])
            if not near:
                raise BookingRefused(f"NOT_AVAILABLE: no free times on {start:%Y-%m-%d}. Ask for another day.")
            raise BookingRefused(f"NOT_AVAILABLE. Offer these instead: {', '.join(fmt_time(t) for t in near)}.")

    # ------------------------------ commit ------------------------------- #
    async def book(self, service: str, date: str, time: str, name: str, phone: str, email: str = "") -> str:
        async with self._lock:
            if self.status == "unconfirmed":
                raise BookingRefused(_failure_text("unconfirmed"))
            d = self._make_draft(service, date, time, name, phone, email)
            if self.booked and self.booked.same_as(d):
                return f"ALREADY_BOOKED for {say_when(d.start)}. Don't book again."
            if self.status != "reviewed" or self.draft is None:
                raise BookingRefused("NOT_REVIEWED: call review_booking first, then ask the caller to confirm.")
            if not self.draft.same_as(d):
                raise BookingRefused(
                    "CHANGED: these details differ from what the caller confirmed. "
                    "Call review_booking with the current details and ask them to confirm again."
                )
            if self.review_turn is None or self.user_turns <= self.review_turn:
                raise BookingRefused("WAIT_FOR_REPLY: the caller hasn't answered the summary yet. Ask and wait.")

            email_used = d.email or self._fallback_email(d.phone.lstrip("+"))
            try:
                uid, cal_status = await self.cal.book(d.start, d.name, email_used, d.phone, d.service)
            except CalError as err:
                if err.kind == "unconfirmed":
                    uid = await self._verify(d.start, email_used)
                    if uid:
                        return self._mark_booked(d, uid, "accepted")
                    self.status = "unconfirmed"
                    logger.error("BOOKING UNCONFIRMED %s %s: %s", d.start, d.phone, err.detail)
                    raise BookingRefused(_failure_text("unconfirmed")) from err
                logger.warning("BOOKING FAILED (%s) %s: %s", err.kind, d.start, err.detail)
                if err.kind == "slot_unavailable":
                    self.status = "collecting"
                    self.draft = None
                raise BookingRefused(_failure_text(err.kind)) from err
            return self._mark_booked(d, uid, cal_status)

    async def _verify(self, start: datetime, email: str) -> str | None:
        find = getattr(self.cal, "find_booking", None)
        if find is None:
            return None
        try:
            return await find(start, email)
        except Exception:  # noqa: BLE001
            return None

    def _mark_booked(self, d: Draft, uid: str, cal_status: str) -> str:
        self.status = "booked"
        self.booked = d
        self.booking_uid = uid
        self.draft = None
        self._remember(uid, d.start, d.service, d.email or self._fallback_email(d.phone.lstrip("+")))
        logger.info("BOOKED uid=%s %s status=%s", uid, d.start.isoformat(), cal_status)
        pending = " It is awaiting the clinic's approval; say so." if cal_status in ("pending", "awaiting_host") else ""
        return (
            f"BOOKED: {d.service}, {say_when(d.start)}.{pending} "
            "Tell the caller, then ask if they need anything else. Don't ask for any details again."
        )


    # ---------------------------- reschedule ----------------------------- #
    def _ref_for(self, uid: str) -> str:
        for ref, k in self.known.items():
            if k.uid == uid:
                return ref
        return ""

    def _remember(self, uid: str, start: datetime, service: str, email: str) -> str:
        ref = self._ref_for(uid) or f"B{len(self.known) + 1}"
        self.known[ref] = Known(uid, start, service, email)
        return ref

    async def find_bookings(self, phone: str, email: str = "") -> str:
        """Read-only lookup of the caller's upcoming bookings by phone (and confirmed email)."""
        e164 = normalize_phone(phone)
        if not e164:
            raise BookingRefused("INVALID_PHONE: that phone number isn't valid. Ask for it once more.")
        self._require_heard(e164)
        emails = [self._fallback_email(e164.lstrip("+"))]
        if (email or "").strip():
            mail = clean_email(email)
            if not mail or mail != self.confirmed_email:
                raise BookingRefused("EMAIL_NOT_CONFIRMED: call read_back_email and get the caller's yes first.")
            emails.insert(0, mail)
        lookup = getattr(self.cal, "upcoming", None)
        found = 0
        for mail in emails:
            if lookup is None:
                break
            try:
                rows = await lookup(mail)
            except CalError as err:
                raise BookingRefused(_failure_text(err.kind, "lookup")) from err
            for row in rows:
                if row["start"] > self._clock():
                    self._remember(row["uid"], row["start"], row.get("service", ""), mail)
                    found += 1
        upcoming = {r: k for r, k in self.known.items() if k.start > self._clock()}
        if not upcoming:
            return ("NONE_FOUND: no upcoming appointment under that number. If they booked with an email, "
                    "ask for it (read_back_email, then find_booking again); otherwise say the clinic team "
                    "will call them to help.")
        listed = "; ".join(f"{r} = {k.service + ', ' if k.service else ''}{say_when(k.start)}"
                           for r, k in upcoming.items())
        many = " Ask which one to move." if len(upcoming) > 1 else ""
        return f"FOUND: {listed}.{many} Then ask for the new day and time if not given yet."

    def _known(self, ref: str) -> tuple[str, Known]:
        key = (ref or "").strip().upper()
        if key not in self.known:
            raise BookingRefused("UNKNOWN_BOOKING: call find_booking first and use its ref (B1, B2...).")
        return key, self.known[key]

    async def review_move(self, ref: str, date: str, time: str) -> str:
        async with self._lock:
            if self.move_unconfirmed:
                raise BookingRefused(_failure_text("unconfirmed", "move"))
            key, k = self._known(ref)
            new_start = parse_start(date, time)
            if new_start == k.start:
                return f"SAME_TIME: {key} is already at {say_when(k.start)}. Nothing to change."
            if self.readback_turn is not None and self.readback_turn == self.user_turns:
                raise BookingRefused("WAIT_FOR_REPLY: you just read back a detail. Ask only that and wait.")
            await self._check_free(new_start)
            self.move = Move(key, k.uid, new_start)
            self.move_turn = self.user_turns
            return (
                f"READY_TO_MOVE: {key} from {say_when(k.start)} to {say_when(new_start)}. Ask in one short "
                "sentence if you should move it (don't say it's moved yet). Move only after the caller agrees."
            )

    async def apply_move(self, ref: str, date: str, time: str) -> str:
        async with self._lock:
            if self.move_unconfirmed:
                raise BookingRefused(_failure_text("unconfirmed", "move"))
            key, k = self._known(ref)
            new_start = parse_start(date, time)
            if k.start == new_start and self.move is None:
                return f"ALREADY_MOVED: {key} is at {say_when(new_start)}. Don't move it again."
            m = self.move
            if m is None or m.ref != key:
                raise BookingRefused("NOT_REVIEWED: call review_reschedule first, then ask the caller to confirm.")
            if m.new_start != new_start or m.uid != k.uid:
                raise BookingRefused("CHANGED: that differs from what the caller confirmed. Call review_reschedule "
                                     "with the current details and ask again.")
            if self.move_turn is None or self.user_turns <= self.move_turn:
                raise BookingRefused("WAIT_FOR_REPLY: the caller hasn't answered yet. Ask and wait.")
            old_start = k.start
            try:
                new_uid, cal_status = await self.cal.reschedule(k.uid, new_start, "Rescheduled by phone")
            except CalError as err:
                if err.kind == "unconfirmed":
                    new_uid = await self._verify(new_start, k.email)
                    if new_uid:
                        return self._mark_moved(key, k, new_uid, new_start, old_start, "accepted")
                    self.move_unconfirmed = True
                    self.move = None
                    logger.error("RESCHEDULE UNCONFIRMED %s -> %s: %s", k.uid, new_start, err.detail)
                    raise BookingRefused(_failure_text("unconfirmed", "move")) from err
                logger.warning("RESCHEDULE FAILED (%s) %s -> %s: %s", err.kind, k.uid, new_start, err.detail)
                self.move = None
                raise BookingRefused(_failure_text(err.kind, "move")) from err
            return self._mark_moved(key, k, new_uid, new_start, old_start, cal_status)

    def _mark_moved(self, key: str, k: Known, new_uid: str, new_start: datetime, old_start: datetime,
                    cal_status: str) -> str:
        if self.booking_uid == k.uid and self.booked is not None:
            self.booking_uid = new_uid
            self.booked = Draft(self.booked.service, new_start, self.booked.name, self.booked.phone, self.booked.email)
        self.known[key] = Known(new_uid, new_start, k.service, k.email)
        self.move = None
        logger.info("RESCHEDULED %s -> uid=%s %s status=%s", k.uid, new_uid, new_start.isoformat(), cal_status)
        pending = " It is awaiting the clinic's approval; say so." if cal_status in ("pending", "awaiting_host") else ""
        return (f"MOVED: {key} from {say_when(old_start)} to {say_when(new_start)}.{pending} Tell the caller, "
                "then ask if they need anything else.")


def _failure_text(kind: str, action: str = "book") -> str:
    if action == "move":
        return {
            "auth": "AUTH_ERROR: the booking system rejected our credentials. Nothing was changed; the original "
                    "appointment stands. The clinic team will call to move it.",
            "unavailable": "SYSTEM_DOWN: the booking system didn't respond. Nothing was changed; the original "
                           "appointment stands. The clinic team will call to move it.",
            "slot_unavailable": "NOT_AVAILABLE: that time was just taken. Nothing was changed. Call "
                                "check_availability and offer two other times.",
            "invalid": "INVALID: the booking system wouldn't move this appointment. Nothing was changed; the "
                       "original appointment stands. The clinic team will call to help.",
            "unconfirmed": "UNCONFIRMED: the booking system didn't confirm whether the appointment was moved. Do NOT "
                           "try again. Tell the caller plainly you couldn't confirm the change and the clinic team "
                           "will call to confirm. Don't say it was moved.",
        }.get(kind, "SYSTEM_DOWN: nothing was changed. The clinic team will call back.")
    if action == "lookup":
        return {
            "auth": "AUTH_ERROR: couldn't look up bookings. The clinic team will call back to help.",
        }.get(kind, "SYSTEM_DOWN: couldn't look up bookings right now. The clinic team will call back to help.")
    return _BOOK_FAILURES.get(kind, "SYSTEM_DOWN: booking failed. Nothing was booked. The clinic team will call back.")


_BOOK_FAILURES = {
    "auth": "AUTH_ERROR: the booking system rejected our credentials. Nothing was booked. "
            "Tell the caller the clinic team will call them back to book; keep their details.",
    "unavailable": "SYSTEM_DOWN: the booking system didn't respond. Nothing was booked. "
                   "Tell the caller the clinic team will call them back; keep their details.",
    "slot_unavailable": "NOT_AVAILABLE: that time was just taken. Nothing was booked. "
                        "Call check_availability for that day and offer two other times.",
    "invalid": "INVALID: the booking system rejected the details. Nothing was booked. "
               "Tell the caller the clinic team will call them back to finish the booking.",
    "invalid_phone": "INVALID_PHONE: the booking system rejected the phone number. Ask for it once more.",
    "unconfirmed": "UNCONFIRMED: the booking system didn't confirm whether the booking went through. "
                   "Do NOT try to book again. Tell the caller plainly you couldn't confirm the booking and the clinic "
                   "team will call to confirm. Don't say it was booked or submitted.",
}
