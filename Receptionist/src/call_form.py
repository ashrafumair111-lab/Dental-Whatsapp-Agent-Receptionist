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
    for key in ("name", "doctor", "service", "reason", "date", "time", "address",
                "father_name", "permanent_address", "temporary_address", "meeting_purpose"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        value = value.strip()
        if re.search(r"[A-Za-z\u0900-\u097f]", value):
            continue
        if key in ("address", "permanent_address", "temporary_address", "father_name", "meeting_purpose") and not re.search(r"[ء-غف-يٹپچڈڑژکگںھہۂۃیئے]", value):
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
        self.test_mode = os.getenv("WHATSAPP_TEST_FORM") == "on"
        self.fields = {}
        self.confirmed_addresses = set()
        self.pending_address = None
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
        return self._record(data)

    async def update_test(self, name: str = "", father_name: str = "",
                          permanent_address: str = "", temporary_address: str = "",
                          meeting_purpose: str = "", same_address: bool = False,
                          confirm_readback: bool = False) -> str:
        """Save supplied or corrected meeting answers in Urdu script, preserving numbers.
        Always include the entire address, including district and region.
        Set same_address only if the caller explicitly says both addresses are the same.
        Set confirm_readback only after the caller agrees to the last address read aloud."""
        data = dict(name=name, father_name=father_name, permanent_address=permanent_address,
                    temporary_address=temporary_address, meeting_purpose=meeting_purpose)
        if same_address and not temporary_address:
            data["temporary_address"] = permanent_address or self.fields.get("permanent_address")
        labels = {"permanent_address": "مستقل", "temporary_address": "عارضی"}
        previous = self.fields.copy()
        result = self._record(data)
        if result.startswith("Invalid fields"):
            return result + ". Ask for the unclear part again before moving on."
        changed = {key for key in labels if previous.get(key) != self.fields.get(key)}
        self.confirmed_addresses.difference_update(changed)
        if confirm_readback and self.pending_address and self.pending_address not in changed:
            self.confirmed_addresses.add(self.pending_address)
        self.pending_address = None
        for key, label in labels.items():
            if key in self.fields and key not in self.confirmed_addresses:
                self.pending_address = key
                value = self.fields[key]
                return (f"Read back the full {label} address now: {value}. "
                        "Ask if correct and wait. On yes call update_call_form with "
                        "confirm_readback=true. On correction submit the complete revised address.")
        missing = [key for key in data if key not in self.fields]
        if missing:
            return result + " Next missing field: " + missing[0]
        return "All five answers recorded. Thank the caller."

    def _record(self, data):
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
                form = dict(self.fields, status="آزمائشی فارم" if self.test_mode else "انکوائری")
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
