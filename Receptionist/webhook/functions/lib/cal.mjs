// Minimal Cal.com v2 client — mirrors the agent's Python toolset.
//
// Endpoints used:
//   GET  /slots       (cal-api-version: 2024-09-04)  – availability
//   POST /bookings    (cal-api-version: 2026-02-25)  – create booking
//   POST /bookings/{uid}/cancel                        – cancel booking

const CAL_API_BASE = 'https://api.cal.com/v2';
const APPOINTMENT_SLUG = '30min';
const DEFAULT_TIMEZONE = 'Asia/Karachi';
const HTTP_TIMEOUT_MS = 10000;

function calHeaders(apiVersion, apiKey) {
  return {
    Authorization: `Bearer ${apiKey}`,
    'cal-api-version': apiVersion,
    'Content-Type': 'application/json',
  };
}

function withTimeout(promise, ms) {
  return Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error('Cal.com timed out')), ms)),
  ]);
}

async function calGet(path, params, apiKey, apiVersion) {
  const qs = new URLSearchParams(params).toString();
  const res = await withTimeout(
    fetch(`${CAL_API_BASE}${path}?${qs}`, {
      method: 'GET',
      headers: calHeaders(apiVersion, apiKey),
    }),
    HTTP_TIMEOUT_MS,
  );
  if (res.status >= 400) {
    throw new Error(`Cal.com ${res.status}: ${await res.text()}`);
  }
  return res.json();
}

async function calPost(path, body, apiKey, apiVersion) {
  const res = await withTimeout(
    fetch(`${CAL_API_BASE}${path}`, {
      method: 'POST',
      headers: calHeaders(apiVersion, apiKey),
      body: JSON.stringify(body),
    }),
    HTTP_TIMEOUT_MS,
  );
  if (res.status >= 400) {
    throw new Error(`Cal.com ${res.status}: ${await res.text()}`);
  }
  return res.json();
}

/** Save a short-lived list of slots for a date (cached in the caller). */
export async function getSlots(date, apiKey, username) {
  const params = {
    username,
    eventTypeSlug: APPOINTMENT_SLUG,
    start: date,
    end: date,
    timeZone: DEFAULT_TIMEZONE,
  };
  const data = await calGet('/slots', params, apiKey, '2024-09-04');
  return data?.data?.[date] ?? [];
}

/**
 * Phone as Cal.com wants it: international E.164. Pakistani local numbers
 * ("0314 2959358", "3142959358", "92314...") become "+923142959358".
 * Returns '' when it doesn't look like a phone number.
 */
export function normalizePhone(raw) {
  let d = String(raw ?? '').trim();
  const plus = d.startsWith('+') || d.startsWith('00');
  d = d.replace(/\D/g, '');
  if (d.startsWith('00')) d = d.slice(2);
  if (!plus) {
    if (/^03\d{9}$/.test(d)) d = '92' + d.slice(1);
    else if (/^3\d{9}$/.test(d)) d = '92' + d;
  }
  return d.length >= 10 && d.length <= 15 ? '+' + d : '';
}

/** Create a booking for the given UTC ISO start and attendee details. */
export async function createBooking({
  apiKey,
  username,
  startIso,
  attendee,
  notes,
}) {
  const phone = normalizePhone(attendee.phone);
  const body = {
    eventTypeSlug: APPOINTMENT_SLUG,
    username,
    start: startIso,
    attendee: { name: attendee.name, email: attendee.email, timeZone: DEFAULT_TIMEZONE },
    // Keep the phone in metadata too, so the clinic has it even if the attendee field rejects it.
    metadata: phone ? { phone } : {},
  };
  if (phone) body.attendee.phoneNumber = phone;
  if (notes) body.bookingFieldsResponses = { notes };

  let data;
  try {
    data = await calPost('/bookings', body, apiKey, '2026-02-25');
  } catch (err) {
    // A 4xx about the phone means nothing was created, so one retry without it is safe.
    if (!body.attendee.phoneNumber || !/Cal\.com 4\d\d/.test(err.message) || !/phone/i.test(err.message)) throw err;
    console.warn('Cal.com rejected attendee.phoneNumber; retrying with phone in metadata only');
    delete body.attendee.phoneNumber;
    data = await calPost('/bookings', body, apiKey, '2026-02-25');
  }
  const booking = Array.isArray(data?.data) ? data.data[0] : data?.data;
  if (data?.status !== 'success' || !booking?.uid) {
    throw new Error('Cal.com did not confirm the booking (no uid in reply)');
  }
  return booking;
}

export async function cancelBooking({ apiKey, uid, reason }) {
  const body = reason ? { cancellationReason: reason } : {};
  return calPost(`/bookings/${uid}/cancel`, body, apiKey, '2026-02-25');
}

/** Convert a Karachi-local date+slot ISO (YYYY-MM-DDTHH:mm:ssZ) to a readable label. */
export function formatSlot(iso) {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  // Karachi is UTC+5 year-round.
  const pk = new Date(dt.getTime() + 5 * 3600 * 1000);
  const hours = String(pk.getUTCHours()).padStart(2, '0');
  const mins = String(pk.getUTCMinutes()).padStart(2, '0');
  return `${hours}:${mins}`;
}
