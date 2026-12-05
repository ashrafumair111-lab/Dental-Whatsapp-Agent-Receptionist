from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Never let a test pick up real Cal.com credentials by accident.
os.environ["CAL_API_KEY"] = "test-key-not-real"
os.environ["CAL_USERNAME"] = "test-user"
os.environ.setdefault("DEFAULT_PHONE_REGION", "PK")

from cal_tools import TZ, CalError  # noqa: E402


def future_day(days: int = 1):
    return (datetime.now(TZ) + timedelta(days=days)).date()


def slot(day, hhmm: str) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return datetime(day.year, day.month, day.day, h, m, tzinfo=TZ)


class FakeCal:
    """In-memory stand-in for cal_tools.Cal. Records every write; makes no network calls."""

    def __init__(self, free: list[datetime] | None = None, *, slots_delay: float = 0.0,
                 book_error: CalError | None = None, book_delay: float = 0.0,
                 found_uid: str | None = None, slots_error: CalError | None = None) -> None:
        self.free = list(free or [])
        self.slots_delay = slots_delay
        self.slots_error = slots_error
        self.book_error = book_error
        self.book_delay = book_delay
        self.found_uid = found_uid
        self.slot_calls = 0
        self.book_calls: list[tuple] = []
        self.closed = False

    async def free_slots(self, day, fresh: bool = False):
        self.slot_calls += 1
        if self.slots_delay:
            await asyncio.sleep(self.slots_delay)
        if self.slots_error:
            raise self.slots_error
        return [t for t in self.free if t.date() == day]

    async def book(self, start, name, email, phone, service=""):
        self.book_calls.append((start, name, email, phone, service))
        if self.book_delay:
            await asyncio.sleep(self.book_delay)
        if self.book_error:
            raise self.book_error
        return f"uid-{len(self.book_calls)}", "accepted"

    async def find_booking(self, start, email):
        return self.found_uid

    async def aclose(self):
        self.closed = True


@pytest.fixture
def day():
    return future_day(1)
