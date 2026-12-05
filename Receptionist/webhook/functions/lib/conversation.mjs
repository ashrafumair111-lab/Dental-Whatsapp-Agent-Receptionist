// Conversation history for Mike (WhatsApp chatbot), kept in Netlify Blobs.
// Key: wa:<wa_id>  Value: { history: [...], updatedAt: epoch ms }

import { connectLambda, getStore, getDeployStore } from '@netlify/blobs';

const STORE_NAME = 'conversations';
const SESSION_TTL_MS = 30 * 60 * 1000; // 30 min of silence = fresh conversation
// Strong reads: an eventual read can hit a replica that hasn't seen our latest
// write yet, and history then looks lost right after saveHistory().
const CONSISTENCY = 'strong';

let platformBlobs = false;

/**
 * Call once per request. Uses the site-scoped Blobs context Netlify gives the
 * function, so no personal token is needed (a stale NETLIFY_BLOBS_TOKEN made
 * every read/write fail with 401 and the bot forgot each message).
 *  - modern functions (export default): context arrives automatically, incl. the
 *    uncached URL that strong reads need;
 *  - Lambda-style functions: context is in event.blobs (cached URL only).
 */
export function initBlobs(event) {
  platformBlobs = false;
  try {
    if (event?.blobs) {
      connectLambda(event);
      platformBlobs = true;
    } else if (globalThis.netlifyBlobsContext || process.env.NETLIFY_BLOBS_CONTEXT) {
      platformBlobs = true;
    }
  } catch (err) {
    console.warn('Blobs platform context unavailable:', err?.message ?? err);
  }
  if (!platformBlobs) console.warn('No Blobs platform context; falling back to NETLIFY_BLOBS_TOKEN');
}

function blobsStore() {
  // 1) Platform context (preferred: scoped to this site, no token).
  if (platformBlobs) return getStore({ name: STORE_NAME });
  // 2) Manual-token store (only if a valid token is configured).
  const siteID = process.env.BLOBS_SITE_ID || process.env.SITE_ID;
  const token = process.env.NETLIFY_BLOBS_TOKEN;
  if (siteID && token) {
    try {
      return getStore({ name: STORE_NAME, siteID, token });
    } catch (err) {
      console.error('getStore(token) failed:', err?.message ?? err);
    }
  }
  // 3) Platform deploy store.
  try {
    return getDeployStore({ name: STORE_NAME });
  } catch (err) {
    console.error('getDeployStore unavailable:', err?.message ?? err);
  }
  // 4) Default platform store.
  return getStore(STORE_NAME);
}

/** Strong read when the environment supports it, else a normal read (never fail the turn on it). */
async function readJSON(store, key) {
  try {
    return await store.get(key, { type: 'json', consistency: CONSISTENCY });
  } catch (err) {
    if (!/uncachedEdgeURL|strong consistency/i.test(String(err?.message))) throw err;
    return store.get(key, { type: 'json' });
  }
}

function now() {
  return Date.now();
}

export async function loadHistory(waId) {
  try {
    const raw = await readJSON(blobsStore(), `wa:${waId}`);
    if (!raw) {
      console.log(`loadHistory(${waId}): none yet`);
      return [];
    }
    if (now() - Number(raw.updatedAt ?? 0) > SESSION_TTL_MS) return [];
    return Array.isArray(raw.history) ? raw.history : [];
  } catch (err) {
    console.error('loadHistory failed (starting fresh):', err?.message ?? err);
    return [];
  }
}

/** Drop the system prompt from stored history; keep the recent tail only. */
export function trimHistory(messages, max = 24) {
  const filtered = messages.filter((m) => m.role !== 'system');
  return filtered.slice(-max);
}

/**
 * Best-effort replay guard: Meta re-delivers a webhook when a run is slow.
 * Returns true if this message id was already handled recently.
 */
export async function seenRecently(id, ttlMs = 10 * 60 * 1000) {
  try {
    const store = blobsStore();
    const key = `seen:${id}`;
    const prev = await readJSON(store, key);
    if (prev && now() - Number(prev.at ?? 0) < ttlMs) return true;
    await store.setJSON(key, { at: now() });
    return false;
  } catch (err) {
    console.error('seenRecently failed (allowing message):', err?.message ?? err);
    return false;
  }
}

export async function saveHistory(waId, history) {
  try {
    await blobsStore().setJSON(`wa:${waId}`, { history: trimHistory(history), updatedAt: now() });
    console.log(`saveHistory(${waId}): saved ${trimHistory(history).length} msgs`);
  } catch (err) {
    console.error('saveHistory failed:', err?.message ?? err);
  }
}
