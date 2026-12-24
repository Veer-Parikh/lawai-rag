import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import { ApiError, fetchActs, fetchMemo, readSession, search, type Session, signInAdmin, storeSession } from "./api.ts";

const KEY = "lawai.session";
const session = (name = "Demo researcher"): Session => ({ token: "a-test-token", name, role: "admin", expires_at: Date.now() / 1000 + 3600 });

/** A browser tab, as far as the client needs one. `refuses` is a private window without storage. */
const store = new Map<string, string>();
let refuses = false;
const guarded = <T>(work: () => T): T => {
  if (refuses) throw new DOMException("The operation is insecure.", "SecurityError");
  return work();
};
(globalThis as unknown as { window: unknown }).window = {
  localStorage: {
    getItem: (key: string) => guarded(() => store.get(key) ?? null),
    setItem: (key: string, value: string) => guarded(() => void store.set(key, value)),
    removeItem: (key: string) => guarded(() => void store.delete(key)),
  },
  addEventListener: () => {},
  removeEventListener: () => {},
};
const answer = (reply: () => unknown) => {
  globalThis.fetch = (async () => reply()) as typeof fetch;
};
const failure = async (work: Promise<unknown>): Promise<ApiError> => {
  const error = await work.then(() => null, (problem) => problem);
  assert.ok(error instanceof ApiError, `an ApiError, not ${error}`);
  return error;
};

beforeEach(() => {
  refuses = false;
  store.clear();
  storeSession(null);
});

test("signing out in another tab signs out this one too", () => {
  storeSession(session());
  assert.equal(readSession()?.role, "admin");
  store.delete(KEY);
  assert.equal(readSession(), null);
});

test("without storage the session lasts as long as the page, and ends with signing out", () => {
  refuses = true;
  storeSession(session());
  assert.equal(readSession()?.name, "Demo researcher");
  storeSession(null);
  assert.equal(readSession(), null);
});

test("a new session that cannot be stored replaces the one that was", () => {
  storeSession(session("First"));
  const { setItem } = window.localStorage;
  window.localStorage.setItem = () => { throw new DOMException("Full", "QuotaExceededError"); };
  storeSession(session("Second"));
  window.localStorage.setItem = setItem;
  assert.equal(readSession()?.name, "Second");
});

test("too many requests name the limit of the route that refused", async () => {
  answer(() => Response.json({ error: "Rate limit exceeded: 5 per 1 minute" }, { status: 429 }));
  assert.match((await failure(signInAdmin("wrong"))).message, /allows 5 /);
  answer(() => Response.json({ error: "Rate limit exceeded: 30 per 1 minute" }, { status: 429 }));
  assert.match((await failure(fetchActs())).message, /allows 30 /);
  answer(() => new Response("busy", { status: 429 }));
  assert.match((await failure(fetchActs())).message, /Too many requests/);
});

test("an answer that breaks off is a lost connection, not a message of the browser", async () => {
  answer(() => new Response(new ReadableStream({ pull: (stream) => stream.error(new TypeError("network error")) })));
  const error = await failure(fetchActs());
  assert.equal(error.status, 0);
  assert.match(error.message, /cannot be reached|broke off/);
});

test("an answer that is no JSON is an error, never an empty result", async () => {
  answer(() => new Response("<html>a proxy</html>"));
  assert.match((await failure(fetchActs())).message, /cannot read/);
  answer(() => new Response(""));
  assert.match((await failure(fetchActs())).message, /cannot read/);
});

const TRACE = "0af7651916cd43dd8448eb211c80319c";

test("a search tells the service the name of its trace, so that the page can open it", async () => {
  let sent = new Headers();
  globalThis.fetch = (async (_: string, init: RequestInit) => {
    sent = new Headers(init.headers);
    return Response.json({});
  }) as typeof fetch;
  await search({ query: "theft" }, TRACE);
  assert.equal(sent.get("traceparent"), `00-${TRACE}-8448eb211c80319c-01`);
  assert.equal(sent.get("content-type"), "application/json");
});

test("a stopped question stays a stop", async () => {
  const stop = new AbortController();
  globalThis.fetch = ((_: string, init: RequestInit) => new Promise((_done, fail) => init.signal!.addEventListener("abort", () => fail(init.signal!.reason)))) as typeof fetch;
  const asked = search({ query: "theft" }, TRACE, stop.signal).then(() => null, (problem) => problem);
  stop.abort();
  assert.ok(!((await asked) instanceof ApiError));
});

test("errors keep the words of the service, and a refused token ends the session", async () => {
  answer(() => Response.json({ detail: "Matter not found" }, { status: 404 }));
  assert.equal((await failure(fetchMemo("x"))).message, "Matter not found");
  answer(() => Response.json({ detail: [{ msg: "Value error, The date is in the future" }] }, { status: 422 }));
  assert.equal((await failure(fetchActs())).message, "The date is in the future");
  storeSession(session());
  answer(() => Response.json({ detail: "Sign in again" }, { status: 401 }));
  await failure(fetchActs());
  assert.equal(readSession(), null);
});

test("a memo is text as it came", async () => {
  answer(() => new Response("# Research memo\n"));
  assert.equal(await fetchMemo("x"), "# Research memo\n");
});
