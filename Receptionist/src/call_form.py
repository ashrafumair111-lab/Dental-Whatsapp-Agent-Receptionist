"""Incremental Urdu intake for WhatsApp calls. No audio or transcript in the form."""
import asyncio
import logging
import os
import re
import time

import httpx

log = logging.getLogger(__name__)


def validated(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a form")
    result = {}
    for key in ("name", "doctor", "service", "reason", "date", "time", "address"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        value = value.strip()
        if re.search(r"[A-Za-z\u0900-\u097f]", value):
            continue
        if key == "address" and not re.search(r"[ء-غف-يٹپچڈڑژکگںھہۂۃیئے]", value):
            continue
        if key in ("date", "time") or re.search(r"[\u0620-\u06ff]", value):
            result[key] = value[:300]
    phone = re.sub(r"[ .()-]", "", str(data.get("phone", "")))
    if re.fullmatch(r"\+?[0-9]{7,15}", phone):
        result["phone"] = phone
    email = str(data.get("email", "")).strip()
    if email.isascii() and re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        result["email"] = email
    return result


class CallForm:
    def __init__(self, room, desk):
        self.room = room
        self.desk = desk
        self.url = os.getenv("SUPABASE_URL", "").rstrip("/")
        self.key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        self.fields = {}
        self.task = None
        self.revision = 0
        self.saved = 0

    async def update(self, name: str = "", phone: str = "", email: str = "",
                     service: str = "", reason: str = "", doctor: str = "",
                     date: str = "", time: str = "", address: str = "") -> str:
        """Record only caller-provided details as soon as known, even without a booking.
        Send changed fields only. Use Urdu script for names, doctor, service, brief reason,
        requested date and time. Use digits for phone and Latin script for email.
        Optional address: only the patient's own physical address volunteered by the caller.
        Write it in Urdu script, keeping house and street numbers. Never ask for it or for
        missing parts, even if validation fails. Exclude clinic addresses and directions.
        Never supply guesses, conversation excerpts or a diagnosis."""
        data = dict(name=name, phone=phone, email=email, service=service,
                    reason=reason, doctor=doctor, date=date, time=time, address=address)
        data = {key: value for key, value in data.items() if value}
        patch = validated(data)
        if patch:
            self.fields.update(patch)
            self.schedule()
        if data.keys() - patch.keys():
            return "Invalid fields: " + ", ".join(sorted(data.keys() - patch.keys()))
        return "Intake noted. Continue the call."

    def schedule(self):
        self.revision = max(time.time_ns() // 1000, self.revision + 1)
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.flush())

    async def flush(self):
        async with httpx.AsyncClient(timeout=4) as client:
            while self.saved < self.revision:
                version = self.revision
                form = dict(self.fields, status="انکوائری")
                booked = self.desk.booked
                if booked and self.desk.booking_uid:
                    form.update(phone=booked.phone, status="بکنگ درج ہوئی",
                                date=booked.start.strftime("%Y-%m-%d"),
                                time=booked.start.strftime("%H:%M"))
                    if booked.email:
                        form["email"] = booked.email
                for attempt in range(3):
                    try:
                        response = await client.post(
                            self.url + "/rest/v1/rpc/save_call_form",
                            headers={"apikey": self.key, "Authorization": f"Bearer {self.key}"},
                            json={"room_id": self.room, "version_no": version, "form": form},
                        )
                        response.raise_for_status()
                        self.saved = version
                        break
                    except httpx.HTTPError:
                        if attempt == 2:
                            log.warning("Could not save WhatsApp call form")
                            if version == self.revision:
                                return
                        else:
                            await asyncio.sleep(0.3 * (attempt + 1))

    async def close(self):
        if self.saved < self.revision and (self.task is None or self.task.done()):
            self.schedule()
        if self.task:
            await self.task


def for_whatsapp(room, desk):
    if not room.startswith("whatsapp-") or os.getenv("WHATSAPP_CALL_FORMS") != "on":
        return None
    form = CallForm(room, desk)
    if not form.url.startswith("https://") or not form.key:
        log.warning("WhatsApp call form configuration incomplete")
        return None
    return form
