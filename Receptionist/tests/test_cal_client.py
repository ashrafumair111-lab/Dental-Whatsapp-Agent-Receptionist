"""Deterministic tests of the Cal.com HTTP client against httpx.MockTransport.

No request leaves the machine; no real booking can be created. These prove request shape
(PKT->UTC, E.164 phone), error classification and the no-blind-retry rule for writes.
"""

from __future__ import annotations

import json
from datetime import datetime

import httpx
import pytest

from cal_tools import TZ, Cal, CalError, normalize_phone, to_utc_z
from conftest import future_day, slot


def cal_with(handler) -> tuple[Cal, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return handler(req)

    cal = Cal(key="test", user="test-user")
    cal.http = httpx.AsyncClient(transport=httpx.MockTransport(wrapped))
    return cal, seen


def posts(seen):
    return [r for r in seen if r.method == "POST"]


# 14. PKT -> UTC conversion and phone normalization
def test_pkt_to_utc():
    assert to_utc_z(datetime(2030, 3, 4, 15, 0, tzinfo=TZ)) == "2030-03-04T10:00:00Z"
    assert to_utc_z(datetime(2030, 3, 4, 2, 30, tzinfo=TZ)) == "2030-03-03T21:30:00Z"


@pytest.mark.parametrize("raw,want", [
    ("0314 2959358", "+923142959358"),
    ("03142959358", "+923142959358"),
    ("+92 314 2959358", "+923142959358"),
    ("0092 314 2959358", "+923142959358"),
    ("+44 20 7946 0958", "+442079460958"),     # valid international number is kept
    ("+1 415 555 2671", "+14155552671"),
    ("12345", None),
    ("", None),
    ("not a number", None),
])
def test_normalize_phone(raw, want):
    assert normalize_phone(raw) == want


# 15. request body shape on success
async def test_book_success_sends_utc_and_e164():
    day = future_day(2)
    start = slot(day, "15:00")

    def h(req):
        return httpx.Response(201, json={"status": "success", "data": {"uid": "abc123", "status": "accepted"}})

    cal, seen = cal_with(h)
    uid, status = await cal.book(start, "Umair", "u@example.com", "+923142959358", "Cleaning")
    assert (uid, status) == ("abc123", "accepted")
    body = json.loads(posts(seen)[0].content)
    assert body["start"] == to_utc_z(start) and body["start"].endswith("T10:00:00Z")
    assert body["attendee"]["phoneNumber"] == "+923142959358"
    assert body["metadata"] == {"phone": "+923142959358", "service": "Cleaning"}
    assert posts(seen)[0].headers["cal-api-version"] == "2026-02-25"


# 15. malformed / failed success replies are never treated as booked
@pytest.mark.parametrize("reply,code", [
    ({"status": "success", "data": {}}, 201),
    ({"status": "error"}, 200),
    ({"data": {"uid": "x"}}, 201),
    ("not json", 201),
])
async def test_malformed_success_is_unconfirmed(reply, code):
    def h(req):
        if isinstance(reply, str):
            return httpx.Response(code, text=reply)
        return httpx.Response(code, json=reply)

    cal, seen = cal_with(h)
    with pytest.raises(CalError) as e:
        await cal.book(slot(future_day(2), "15:00"), "U", "u@example.com", "+923142959358")
    assert e.value.kind == "unconfirmed"
    assert len(posts(seen)) == 1


async def test_recurring_list_reply_uses_first_uid():
    cal, _ = cal_with(lambda r: httpx.Response(201, json={"status": "success", "data": [{"uid": "r1"}]}))
    assert (await cal.book(slot(future_day(2), "15:00"), "U", "u@example.com", "+923142959358"))[0] == "r1"


# 10. expired key -> auth, not retried
async def test_expired_key_is_auth_error():
    cal, seen = cal_with(lambda r: httpx.Response(
        401, json={"status": "error", "error": {"message": "ApiAuthStrategy - api key - Your api key is expired"}}))
    with pytest.raises(CalError) as e:
        await cal.book(slot(future_day(2), "15:00"), "U", "u@example.com", "+923142959358")
    assert e.value.kind == "auth" and "expired" in e.value.detail
    assert len(posts(seen)) == 1


async def test_slots_auth_error():
    cal, _ = cal_with(lambda r: httpx.Response(401, json={"status": "error", "error": {"message": "expired"}}))
    with pytest.raises(CalError) as e:
        await cal.free_slots(future_day(2))
    assert e.value.kind == "auth"


# 11. timeout after the request was sent -> unconfirmed, sent exactly once
async def test_booking_read_timeout_not_retried():
    def h(req):
        raise httpx.ReadTimeout("slow", request=req)

    cal, seen = cal_with(h)
    with pytest.raises(CalError) as e:
        await cal.book(slot(future_day(2), "15:00"), "U", "u@example.com", "+923142959358")
    assert e.value.kind == "unconfirmed"
    assert len(posts(seen)) == 1


async def test_booking_connect_error_is_safe_failure():
    def h(req):
        raise httpx.ConnectError("down", request=req)

    cal, seen = cal_with(h)
    with pytest.raises(CalError) as e:
        await cal.book(slot(future_day(2), "15:00"), "U", "u@example.com", "+923142959358")
    assert e.value.kind == "unavailable"
    assert len(posts(seen)) == 1


async def test_booking_5xx_is_unconfirmed_not_retried():
    cal, seen = cal_with(lambda r: httpx.Response(502, text="bad gateway"))
    with pytest.raises(CalError) as e:
        await cal.book(slot(future_day(2), "15:00"), "U", "u@example.com", "+923142959358")
    assert e.value.kind == "unconfirmed" and len(posts(seen)) == 1


# a phone-format rejection is retried once (4xx = nothing created) and keeps the phone in metadata
async def test_phone_rejection_retries_once_keeping_metadata_phone():
    calls = []

    def h(req):
        body = json.loads(req.content)
        calls.append(body)
        if "phoneNumber" in body["attendee"]:
            return httpx.Response(400, json={"status": "error", "error": {"message": "Invalid phone number"}})
        return httpx.Response(201, json={"status": "success", "data": {"uid": "p1"}})

    cal, seen = cal_with(h)
    assert (await cal.book(slot(future_day(2), "15:00"), "U", "u@example.com", "+923142959358"))[0] == "p1"
    assert len(calls) == 2 and calls[1]["metadata"]["phone"] == "+923142959358"


# any other 400 is NOT retried (the old code re-posted on every 400)
async def test_slot_conflict_not_retried():
    cal, seen = cal_with(lambda r: httpx.Response(
        400, json={"status": "error", "error": {"message": "User either already has booking at this time or is not available"}}))
    with pytest.raises(CalError) as e:
        await cal.book(slot(future_day(2), "15:00"), "U", "u@example.com", "+923142959358")
    assert e.value.kind == "slot_unavailable" and len(posts(seen)) == 1


# 9. slow slots: bounded retries (2), then a clear failure
async def test_slots_timeout_bounded_retries():
    def h(req):
        raise httpx.ReadTimeout("slow", request=req)

    cal, seen = cal_with(h)
    with pytest.raises(CalError) as e:
        await cal.free_slots(future_day(2))
    assert e.value.kind == "unavailable" and len(seen) == 2


async def test_slots_parsed_to_pkt_and_cached():
    day = future_day(2)
    d = day.isoformat()

    def h(req):
        return httpx.Response(200, json={"status": "success", "data": {d: [{"start": f"{d}T10:00:00.000Z"},
                                                                         {"start": "bad"}]}})

    cal, seen = cal_with(h)
    got = await cal.free_slots(day)
    assert got == [slot(day, "15:00")]
    await cal.free_slots(day)
    assert len(seen) == 1                 # second lookup served from the 60s cache
    await cal.free_slots(day, fresh=True)
    assert len(seen) == 2


async def test_find_booking_matches_start():
    start = slot(future_day(2), "15:00")

    def h(req):
        assert req.headers["cal-api-version"] == "2026-05-01"
        return httpx.Response(200, json={"status": "success", "data": [
            {"uid": "other", "start": to_utc_z(slot(future_day(2), "16:00")), "status": "accepted"},
            {"uid": "mine", "start": to_utc_z(start).replace("Z", ".000Z"), "status": "accepted"}]})

    cal, _ = cal_with(h)
    assert await cal.find_booking(start, "u@example.com") == "mine"


# 5/14. exact digit read-back comes from code, not the model
@pytest.mark.parametrize("e164,want", [
    ("+923142959358", "0 3 1 4, 2 9 5, 9 3 5 8"),
    ("+923001234567", "0 3 0 0, 1 2 3, 4 5 6 7"),
    ("+442079460958", "plus 4 4, 2 0, 7 9 4 6, 0 9 5 8"),
])
def test_say_phone(e164, want):
    from cal_tools import say_phone
    assert say_phone(e164) == want


# reschedule: one POST to /bookings/{uid}/reschedule with the UTC start; never retried
async def test_reschedule_posts_once_and_returns_new_uid():
    d = future_day(2)
    cal, seen = cal_with(lambda r: httpx.Response(200, json={"status": "success",
                                                             "data": {"uid": "new-1", "status": "accepted"}}))
    uid, status = await cal.reschedule("old-1", slot(d, "17:00"), "Rescheduled by phone")
    req = posts(seen)[0]
    assert req.url.path == "/v2/bookings/old-1/reschedule" and req.headers["cal-api-version"] == "2026-02-25"
    assert json.loads(req.content)["start"] == to_utc_z(slot(d, "17:00")) and (uid, status) == ("new-1", "accepted")


@pytest.mark.parametrize("code,kind", [(500, "unconfirmed"), (400, "invalid"), (409, "slot_unavailable"),
                                       (401, "auth")])
async def test_reschedule_errors_classified_not_retried(code, kind):
    cal, seen = cal_with(lambda r: httpx.Response(code, json={"error": {"message": "nope"}}))
    with pytest.raises(CalError) as err:
        await cal.reschedule("old-1", slot(future_day(2), "17:00"))
    assert err.value.kind == kind and len(posts(seen)) == 1


async def test_reschedule_timeout_unconfirmed():
    def boom(r):
        raise httpx.ReadTimeout("slow")
    cal, seen = cal_with(boom)
    with pytest.raises(CalError) as err:
        await cal.reschedule("old-1", slot(future_day(2), "17:00"))
    assert err.value.kind == "unconfirmed" and len(seen) == 1


async def test_upcoming_parses_and_skips_cancelled():
    d = future_day(3)
    rows = [{"uid": "a", "start": to_utc_z(slot(d, "16:00")), "status": "accepted", "metadata": {"service": "Cleaning"}},
            {"uid": "b", "start": to_utc_z(slot(d, "11:00")), "status": "cancelled"}]
    cal, seen = cal_with(lambda r: httpx.Response(200, json={"status": "success", "data": rows}))
    out = await cal.upcoming("x@example.com")
    assert seen[0].method == "GET" and seen[0].url.params["status"] == "upcoming"
    assert out == [{"uid": "a", "start": slot(d, "16:00"), "service": "Cleaning"}]
