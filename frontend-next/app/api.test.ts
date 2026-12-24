import assert from "node:assert/strict";
import { beforeEach, mock, test } from "node:test";
import { ApiError, chat, type ChatEvent, fetchActs, fetchMatters, fetchMemo, readSession, type Session, signInAdmin, storeSession } from "./api.ts";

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

/** The body of an answer that comes in pieces. After the last piece it ends, breaks, or says nothing more. */
const pieces = (texts: string[], end: "close" | "break" | "silence" = "close") => (_: string, init: RequestInit) => {
  const rest = [...texts];
  return new Response(new ReadableStream<Uint8Array>({
    start: (stream) => init.signal?.addEventListener("abort", () => stream.error(init.signal!.reason)),
    pull(stream) {
      const next = rest.shift();
      if (next !== undefined) stream.enqueue(new TextEncoder().encode(next));
      else if (end === "break") stream.error(new TypeError("network error"));
      else if (end === "close") stream.close();
      else return new Promise(() => {});
    },
  }, { highWaterMark: 0 }));
};
const streams = (reply: (path: string, init: RequestInit) => Response | Promise<Response>) => {
  globalThis.fetch = (async (path: string, init: RequestInit) => reply(path, init)) as typeof fetch;
};
async function hear(signal = new AbortController().signal) {
  const heard: ChatEvent[] = [];
  const error = await (async () => {
    for await (const event of chat({ query: "theft" }, TRACE, signal)) heard.push(event);
  })().then(() => null, (problem) => problem);
  return { heard, names: heard.map(({ name }) => name), error };
}
const event = (name: string, data: unknown) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;

test("an answer comes as events, and the question is in the body with the name of its trace", async () => {
  let asked: RequestInit = {};
  streams((path, init) => {
    assert.match(path, /\/chat\/stream$/);
    asked = init;
    return pieces([": ping\n\n", event("meta", { route: "search" }), event("token", { text: "Theft " }), event("token", { text: "is" }), event("final", { state: "answered", text: "Theft is [1]." })])(path, init);
  });
  const { heard, error } = await hear();
  assert.equal(error, null);
  assert.deepEqual(heard.map(({ name, data }) => [name, "text" in data ? data.text : ""]), [["meta", ""], ["token", "Theft "], ["token", "is"], ["final", "Theft is [1]."]]);
  assert.equal(new Headers(asked.headers).get("traceparent"), `00-${TRACE}-8448eb211c80319c-01`);
  assert.equal(new Headers(asked.headers).get("content-type"), "application/json");
  assert.deepEqual([asked.method, asked.body], ["POST", '{"query":"theft"}']);
});

test("an answer without an end is a broken connection, never a whole answer", async () => {
  const begun = [event("meta", {}), event("token", { text: "Theft is" })];
  for (const reply of [pieces(begun), pieces(begun, "break"), pieces([...begun, "event: final\ndata: {"])]) {
    streams(reply);
    const { names, error } = await hear();
    assert.deepEqual(names, ["meta", "token"]);
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 0);
    assert.match(error.message, /broke before the answer was complete/);
  }
  streams(pieces([]));
  assert.match((await hear()).error.message, /broke before/);
});

test("an answer that was refused as an event is one, and one that was refused before has its status", async () => {
  streams(pieces([event("meta", {}), event("error", { kind: "quota", message: "The daily limit is reached." })]));
  assert.deepEqual(await hear().then(({ names, error }) => [names, error]), [["meta", "error"], null]);
  streams(() => Response.json({ detail: "Search is unavailable: Qdrant" }, { status: 503 }));
  const { error } = await hear();
  assert.deepEqual([error.status, error.message], [503, "Search is unavailable: Qdrant"]);
  streams(pieces(["event: meta\ndata: <html>\n\n"]));
  assert.match((await hear()).error.message, /cannot read/);
  streams(() => Promise.reject(new TypeError("Failed to fetch")));
  assert.match((await hear()).error.message, /cannot be reached/);
});

test("the minute begins again with every piece of an answer", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    streams(pieces([event("meta", {}), event("token", { text: "a" })], "silence"));
    const answer = chat({ query: "theft" }, TRACE, new AbortController().signal);
    await answer.next();
    mock.timers.tick(59_000);
    await answer.next();
    mock.timers.tick(59_000);
    const next = answer.next().then(() => null, (problem) => problem);
    mock.timers.tick(1_000);
    const error = await next;
    assert.ok(error instanceof ApiError);
    assert.match(error.message, /longer than a minute/);
  } finally {
    mock.timers.reset();
  }
});

test("a stopped question stays a stop, before the answer and in the middle of it", async () => {
  const stop = new AbortController();
  globalThis.fetch = ((_: string, init: RequestInit) => new Promise((_done, fail) => init.signal!.addEventListener("abort", () => fail(init.signal!.reason)))) as typeof fetch;
  const asked = hear(stop.signal);
  stop.abort();
  assert.ok(!((await asked).error instanceof ApiError));

  const later = new AbortController();
  streams(pieces([event("meta", {})], "silence"));
  const answer = chat({ query: "theft" }, TRACE, later.signal);
  await answer.next();
  const next = answer.next().then(() => null, (problem) => problem);
  later.abort();
  const error = await next;
  assert.ok(error && !(error instanceof ApiError));
});

test("a request that takes a minute has failed, also while its body arrives", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    streams(pieces(["["], "silence"));
    const asked = failure(fetchMatters());
    await new Promise((done) => setImmediate(done));
    mock.timers.tick(60_000);
    assert.match((await asked).message, /longer than a minute/);
  } finally {
    mock.timers.reset();
  }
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
