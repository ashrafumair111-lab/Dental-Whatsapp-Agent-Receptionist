"""Cal.com helpers: thin HTTP client plus pure formatting/normalization helpers."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from datetime import date as Date, datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

import httpx
import phonenumbers

logger = logging.getLogger("clinic")

API = "https://api.cal.com/v2"
SLUG = "30min"
TZ_NAME = "Asia/Karachi"
SLOTS_VERSION = "2024-09-04"
BOOKINGS_VERSION = "2026-02-25"   # create booking (documented as required)
LIST_VERSION = "2026-05-01"       # list bookings (used only to verify an unconfirmed write)

# Reads may retry quickly; a slow slots lookup is bounded at roughly 2 x 9s, not 3 x 15s.
READ_TIMEOUT = httpx.Timeout(6.0, connect=3.0)
WRITE_TIMEOUT = httpx.Timeout(15.0, connect=4.0)
SLOT_CACHE_SECONDS = 60.0


def _load_tz() -> tzinfo:
    try:
        return ZoneInfo(TZ_NAME)
    except Exception:
        return timezone(timedelta(hours=5))


TZ = _load_tz()
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def now() -> datetime:
    return datetime.now(TZ)


def fmt_time(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


def say_when(dt: datetime) -> str:
    return f"{DAYS[dt.weekday()]}, {dt.day} {dt.strftime('%B')} at {fmt_time(dt)}"


def to_utc_z(dt: datetime) -> str:
    """Clinic-local aware datetime -> Cal.com UTC string, e.g. 15:00 PKT -> ...T10:00:00Z."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------ phone helpers ------------------------------ #
def normalize_phone(raw: str, region: str | None = None) -> str | None:
    """Spoken/typed number -> E.164, or None if it isn't a valid number.

    Numbers without a country code use DEFAULT_PHONE_REGION (PK by default), so
    '0314 2959358' -> '+923142959358'. Numbers with '+' / '00' keep their country.
    """
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(r"^\s*00", "+", text)
    region = region or os.environ.get("DEFAULT_PHONE_REGION", "PK") or "PK"
    try:
        num = phonenumbers.parse(text, None if text.startswith("+") else region)
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_valid_number(num):
        return None
    return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)


def say_phone(e164: str) -> str:
    """Digit-grouped read-back in the caller's own format: '+923142959358' -> '0 3 1 4, 2 9 5 9 3 5 8'."""
    num = phonenumbers.parse(e164, None)
    region = os.environ.get("DEFAULT_PHONE_REGION", "PK") or "PK"
    fmt = (phonenumbers.PhoneNumberFormat.NATIONAL if phonenumbers.region_code_for_number(num) == region
           else phonenumbers.PhoneNumberFormat.INTERNATIONAL)
    text = phonenumbers.format_number(num, fmt)
    groups: list[str] = []
    for g in re.findall(r"\d+", text):
        while len(g) > 4:            # long runs are hard to follow by ear: 2959358 -> 295, 9358
            groups.append(g[:3])
            g = g[3:]
        groups.append(g)
    spoken = ", ".join(" ".join(g) for g in groups)
    return ("plus " + spoken) if text.startswith("+") else spoken


# ------------------------------ email helpers ------------------------------ #
EMAIL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._%+\-]*@(?:[A-Za-z0-9\-]+\.)+[A-Za-z]{2,}$")
_SAY = {".": "dot", "_": "underscore", "-": "dash", "+": "plus"}
_COMMON = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com"}


def clean_email(raw: str) -> str | None:
    """'m i k e at gmail dot com' or 'mike@gmail.com' -> 'mike@gmail.com', else None."""
    t = (raw or "").strip().lower()
    if "@" not in t:
        t = re.sub(r"\s+(?:at the rate|at)\s+", "@", t)
    t = re.sub(r"\s+dot\s+", ".", t)
    t = re.sub(r"\s+(?:underscore|under score)\s+", "_", t)
    t = re.sub(r"\s+(?:dash|hyphen)\s+", "-", t)
    t = re.sub(r"\s+plus\s+", "+", t)
    t = re.sub(r"\s+", "", t).rstrip(".,;:")
    return t if EMAIL_RE.match(t) else None


def spell_email(email: str) -> str:
    """Letter by letter, the way a receptionist reads it back."""
    local, domain = email.split("@")

    def spell(s: str) -> str:
        return " ".join(_SAY.get(c, c) for c in s)

    dom = f"{domain.split('.')[0]} dot com" if domain in _COMMON else spell(domain)
    return f"{spell(local)} at {dom}"


# -------------------------------- Cal.com --------------------------------- #
class CalError(Exception):
    """A Cal.com failure with a kind the agent can act on.

    kind:
      auth             - key expired/invalid; nothing was booked
      slot_unavailable - the slot was taken / not bookable; nothing was booked
      invalid          - Cal.com rejected the input; nothing was booked
      unavailable      - request never reached Cal.com or was refused before processing
      unconfirmed      - the write may or may not have happened (timeout, 5xx, malformed reply)
    """

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind
        self.detail = detail


_SLOT_WORDS = re.compile(r"slot|availab|already (?:has|booked)|booked|conflict|no_available_users|busy", re.I)
_PHONE_WORDS = re.compile(r"phone", re.I)


def _error_text(r: httpx.Response) -> str:
    try:
        body = r.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            return str(err.get("message") or err.get("code") or body)[:300]
        return str(body.get("message", body) if isinstance(body, dict) else body)[:300]
    except Exception:
        return r.text[:300]


class Cal:
    def __init__(self, key: str | None = None, user: str | None = None) -> None:
        self.key = (key if key is not None else os.environ["CAL_API_KEY"]).strip()
        self.user = (user if user is not None else os.environ["CAL_USERNAME"]).strip()
        self.http = httpx.AsyncClient()
        self._slot_cache: dict[str, tuple[float, list[datetime]]] = {}

    async def aclose(self) -> None:
        await self.http.aclose()

    def _headers(self, version: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}", "cal-api-version": version}

    # ---------------------------- availability ---------------------------- #
    async def free_slots(self, day: Date, *, fresh: bool = False) -> list[datetime]:
        d = day.isoformat()
        hit = self._slot_cache.get(d)
        if hit and not fresh and time.monotonic() - hit[0] < SLOT_CACHE_SECONDS:
            return list(hit[1])
        params = {"username": self.user, "eventTypeSlug": SLUG, "start": d, "end": d, "timeZone": TZ_NAME}
        r = None
        for attempt in range(2):
            try:
                r = await self.http.get(API + "/slots", params=params, headers=self._headers(SLOTS_VERSION),
                                        timeout=READ_TIMEOUT)
            except httpx.HTTPError as err:
                if attempt == 1:
                    raise CalError("unavailable", type(err).__name__) from err
                await asyncio.sleep(0.3)
                continue
            if r.status_code in (429, 502, 503, 504) and attempt == 0:
                await asyncio.sleep(0.3)
                continue
            break
        assert r is not None
        if r.status_code in (401, 403):
            raise CalError("auth", _error_text(r))
        if r.status_code >= 400:
            logger.warning("Cal.com GET /slots -> %s %s", r.status_code, _error_text(r))
            raise CalError("unavailable" if r.status_code >= 500 else "invalid", _error_text(r))
        out = []
        for slot in (r.json().get("data") or {}).get(d, []):
            try:
                dt = datetime.fromisoformat(slot["start"].replace("Z", "+00:00"))
            except (KeyError, ValueError, TypeError, AttributeError):
                continue
            out.append(dt.astimezone(TZ).replace(second=0, microsecond=0))
        out.sort()
        self._slot_cache[d] = (time.monotonic(), out)
        return list(out)

    def forget_slots(self, day: Date) -> None:
        self._slot_cache.pop(day.isoformat(), None)

    # ------------------------------- booking ------------------------------ #
    async def _post_booking(self, body: dict) -> dict:
        """One POST, never retried here. Raises CalError with a precise kind."""
        try:
            r = await self.http.post(API + "/bookings", json=body, headers=self._headers(BOOKINGS_VERSION),
                                     timeout=WRITE_TIMEOUT)
        except (httpx.ConnectError, httpx.ConnectTimeout) as err:
            # The request never reached Cal.com: nothing was created.
            raise CalError("unavailable", type(err).__name__) from err
        except httpx.HTTPError as err:
            # Sent, but no reply (read timeout, dropped connection): outcome unknown.
            raise CalError("unconfirmed", type(err).__name__) from err

        if r.status_code in (401, 403):
            raise CalError("auth", _error_text(r))
        if r.status_code == 429:
            raise CalError("unavailable", "rate limited")
        if r.status_code >= 500:
            raise CalError("unconfirmed", f"HTTP {r.status_code}")
        if r.status_code >= 400:
            text = _error_text(r)
            logger.warning("Cal.com POST /bookings -> %s %s", r.status_code, text)
            if _PHONE_WORDS.search(text):
                raise CalError("invalid_phone", text)
            if r.status_code == 409 or _SLOT_WORDS.search(text):
                raise CalError("slot_unavailable", text)
            raise CalError("invalid", text)
        try:
            return r.json()
        except ValueError as err:
            raise CalError("unconfirmed", "non-JSON success reply") from err

    @staticmethod
    def _uid_from(reply: dict) -> tuple[str, str]:
        if not isinstance(reply, dict) or reply.get("status") != "success":
            raise CalError("unconfirmed", "reply without status=success")
        data = reply.get("data")
        if isinstance(data, list):  # recurring bookings come back as a list
            data = data[0] if data else None
        uid = data.get("uid") if isinstance(data, dict) else None
        if not isinstance(uid, str) or not uid:
            raise CalError("unconfirmed", "reply without a booking uid")
        status = str(data.get("status") or "accepted")
        if status in ("rejected", "cancelled"):
            raise CalError("invalid", f"booking {status}")
        return uid, status

    async def book(self, start: datetime, name: str, email: str, phone_e164: str,
                   service: str = "") -> tuple[str, str]:
        """Create one booking. Returns (uid, status). Never blindly retries a write."""
        attendee = {"name": name, "email": email, "timeZone": TZ_NAME}
        meta = {"phone": phone_e164}
        if service:
            meta["service"] = service[:500]
        body = {
            "eventTypeSlug": SLUG,
            "username": self.user,
            "start": to_utc_z(start),
            "attendee": {**attendee, "phoneNumber": phone_e164},
            "metadata": meta,
        }
        try:
            reply = await self._post_booking(body)
        except CalError as err:
            if err.kind != "invalid_phone":
                raise
            # A 4xx means nothing was created, so one retry is safe. Keep the phone in
            # metadata so the clinic still has it even if the attendee field rejects it.
            logger.warning("Cal.com rejected attendee.phoneNumber; retrying with phone in metadata only")
            body["attendee"] = attendee
            reply = await self._post_booking(body)
        self.forget_slots(start.date())
        return self._uid_from(reply)

    async def upcoming(self, email: str) -> list[dict]:
        """Read-only: the attendee's upcoming bookings as [{uid, start, service}], soonest first."""
        params = {"attendeeEmail": email, "status": "upcoming", "sortStart": "asc", "limit": 10}
        try:
            r = await self.http.get(API + "/bookings", params=params, headers=self._headers(LIST_VERSION),
                                    timeout=READ_TIMEOUT)
        except httpx.HTTPError as err:
            raise CalError("unavailable", type(err).__name__) from err
        if r.status_code in (401, 403):
            raise CalError("auth", _error_text(r))
        if r.status_code >= 400:
            logger.warning("Cal.com GET /bookings -> %s %s", r.status_code, _error_text(r))
            raise CalError("unavailable" if r.status_code >= 500 else "invalid", _error_text(r))
        out = []
        for b in r.json().get("data") or []:
            if not isinstance(b, dict) or b.get("status") in ("cancelled", "rejected"):
                continue
            try:
                start = datetime.fromisoformat(str(b["start"]).replace("Z", "+00:00")).astimezone(TZ)
            except (KeyError, ValueError):
                continue
            uid = b.get("uid")
            if isinstance(uid, str) and uid:
                meta = b.get("metadata") if isinstance(b.get("metadata"), dict) else {}
                out.append({"uid": uid, "start": start.replace(second=0, microsecond=0),
                            "service": str(meta.get("service") or "")})
        out.sort(key=lambda x: x["start"])
        return out

    async def reschedule(self, uid: str, new_start: datetime, reason: str = "") -> tuple[str, str]:
        """Move a booking. One POST, never retried. Returns (new_uid, status); the old uid is retired."""
        body = {"start": to_utc_z(new_start)}
        if reason:
            body["reschedulingReason"] = reason[:200]
        try:
            r = await self.http.post(f"{API}/bookings/{uid}/reschedule", json=body,
                                     headers=self._headers(BOOKINGS_VERSION), timeout=WRITE_TIMEOUT)
        except (httpx.ConnectError, httpx.ConnectTimeout) as err:
            raise CalError("unavailable", type(err).__name__) from err
        except httpx.HTTPError as err:
            raise CalError("unconfirmed", type(err).__name__) from err
        if r.status_code in (401, 403):
            raise CalError("auth", _error_text(r))
        if r.status_code == 429:
            raise CalError("unavailable", "rate limited")
        if r.status_code >= 500:
            raise CalError("unconfirmed", f"HTTP {r.status_code}")
        if r.status_code >= 400:
            text = _error_text(r)
            logger.warning("Cal.com POST /bookings/%s/reschedule -> %s %s", uid, r.status_code, text)
            if r.status_code == 409 or _SLOT_WORDS.search(text):
                raise CalError("slot_unavailable", text)
            raise CalError("invalid", text)
        try:
            reply = r.json()
        except ValueError as err:
            raise CalError("unconfirmed", "non-JSON success reply") from err
        self.forget_slots(new_start.date())
        return self._uid_from(reply)

    async def find_booking(self, start: datetime, email: str) -> str | None:
        """Read-only check after an unconfirmed write: does a booking at `start` for `email` exist?"""
        params = {
            "attendeeEmail": email,
            "afterStart": to_utc_z(start - timedelta(minutes=1)),
            "beforeEnd": to_utc_z(start + timedelta(hours=2)),
            "limit": 10,
        }
        try:
            r = await self.http.get(API + "/bookings", params=params, headers=self._headers(LIST_VERSION),
                                    timeout=READ_TIMEOUT)
            if r.status_code >= 400:
                return None
            for b in r.json().get("data") or []:
                st = str(b.get("start", "")).replace(".000", "")
                if st.startswith(to_utc_z(start)[:16]) and b.get("status") not in ("cancelled", "rejected"):
                    return b.get("uid")
        except Exception:  # noqa: BLE001 - verification is best-effort
            return None
        return None
