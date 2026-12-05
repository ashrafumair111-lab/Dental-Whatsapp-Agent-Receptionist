"""Code-owned booking state for one call.

The LLM interprets the caller; this class owns what must be exact:
  - validation and normalization of the details (phone -> E.164, PKT date/time)
  - the reviewed snapshot the caller is asked to confirm
  - approval ordering: booking needs a *later* caller message than the review
  - exactly-once writes: no duplicate bookings from repeated "yes" or retries
  - honest outcomes: BOOKED only with a uid from Cal.com
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from cal_tools import TZ, CalError, clean_email, fmt_time, normalize_phone, now, say_phone, say_when

logger = logging.getLogger("clinic")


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

    # ------------------------------ events ------------------------------- #
    def note_user_message(self) -> None:
        self.user_turns += 1

    def facts(self) -> str:
        """Code-owned booking state, for the LLM when older history is trimmed."""
        parts = []
        if self.status == "booked" and self.booked:
            b = self.booked
            parts.append(f"BOOKED: {b.service}, {say_when(b.start)} for {b.name}, {b.phone} (ref {self.booking_uid}).")
        if self.status == "reviewed" and self.draft:
            d = self.draft
            parts.append(f"Awaiting caller's yes: {d.service}, {say_when(d.start)} for {d.name}, {d.phone}.")
        if self.status == "unconfirmed":
            parts.append("Booking UNCONFIRMED; never retry.")
        if self.confirmed_email:
            parts.append(f"Confirmed email: {self.confirmed_email}.")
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
        mail = None
        if (email or "").strip():
            mail = clean_email(email)
            if not mail or mail != self.confirmed_email:
                raise BookingRefused("EMAIL_NOT_CONFIRMED: call read_back_email and get the caller's yes first.")
        return Draft(service.strip(), start, " ".join(name.split()), e164, mail)

    # ------------------------------ review ------------------------------- #
    async def review(self, service: str, date: str, time: str, name: str, phone: str, email: str = "") -> str:
        async with self._lock:
            if self.status == "unconfirmed":
                raise BookingRefused(_failure_text("unconfirmed"))
            d = self._make_draft(service, date, time, name, phone, email)
            if self.status == "booked" and self.booked and self.booked.same_as(d):
                return f"ALREADY_BOOKED for {say_when(d.start)} (ref {self.booking_uid}). Don't book again."
            if self.readback_turn is not None and self.readback_turn == self.user_turns:
                # A read-back question is pending in this same reply; only one question gets spoken, so a
                # summary now would go unheard and the caller's "yes" would answer the read-back instead.
                raise BookingRefused("WAIT_FOR_REPLY: you just read back a detail. Ask only that and wait; "
                                     "call review_booking after the caller answers.")
            if d.start <= self._clock():
                raise BookingRefused("INVALID: that time has passed. Ask for a later time.")
            free = await self._slots(d.start.date())
            if d.start not in free:
                near = sorted(sorted(free, key=lambda t: abs((t - d.start).total_seconds()))[:2])
                if not near:
                    raise BookingRefused(f"NOT_AVAILABLE: no free times on {d.start:%Y-%m-%d}. Ask for another day.")
                raise BookingRefused(f"NOT_AVAILABLE. Offer these instead: {', '.join(fmt_time(t) for t in near)}.")
            existing = self.booked if self.status == "booked" else None
            self.draft = d
            self.review_turn = self.user_turns
            self.status = "reviewed"
            ready = (
                f"READY_TO_CONFIRM: {d.service}, {say_when(d.start)}. "
                "Summarize service, day and time in one short sentence and ask if you should book it "
                "(don't say it's booked yet). Don't reread name, phone or email. "
                "Book only after the caller agrees in their reply."
            )
            if existing is not None:
                # A second booking in the same call is either a reschedule (which this agent can't do)
                # or a genuinely additional visit. The model decides which; code states the fact.
                return (
                    f"EXISTING_BOOKING: this caller is already booked for {existing.service}, "
                    f"{say_when(existing.start)} (ref {self.booking_uid}). If they want to MOVE that "
                    "appointment, don't book: say you can't reschedule on this call and the clinic team "
                    "will call them to move it. Only if they want an ADDITIONAL separate appointment: " + ready
                )
            return ready

    # ------------------------------ commit ------------------------------- #
    async def book(self, service: str, date: str, time: str, name: str, phone: str, email: str = "") -> str:
        async with self._lock:
            if self.status == "unconfirmed":
                raise BookingRefused(_failure_text("unconfirmed"))
            d = self._make_draft(service, date, time, name, phone, email)
            if self.status == "booked" and self.booked and self.booked.same_as(d):
                return f"ALREADY_BOOKED for {say_when(d.start)} (ref {self.booking_uid}). Don't book again."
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
        logger.info("BOOKED uid=%s %s status=%s", uid, d.start.isoformat(), cal_status)
        pending = " It is awaiting the clinic's approval; say so." if cal_status in ("pending", "awaiting_host") else ""
        return (
            f"BOOKED: {d.service}, {say_when(d.start)} (ref {uid}).{pending} "
            "Tell the caller, then ask if they need anything else. Don't ask for any details again."
        )


def _failure_text(kind: str) -> str:
    return {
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
    }.get(kind, "SYSTEM_DOWN: booking failed. Nothing was booked. The clinic team will call back.")
