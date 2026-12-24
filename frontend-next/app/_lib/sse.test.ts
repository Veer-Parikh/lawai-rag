import assert from "node:assert/strict";
import { test } from "node:test";
import { readEvents } from "./sse.ts";

const bytes = (text: string) => new TextEncoder().encode(text);

/** A body that arrives in these pieces. `left` tells whether the reader let go of it. */
function body(pieces: Uint8Array[], end: "close" | "break" = "close") {
  const seen = { left: false };
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      const next = pieces.shift();
      if (next) controller.enqueue(next);
      else if (end === "break") controller.error(new TypeError("network error"));
      else controller.close();
    },
    cancel() { seen.left = true; },
  }, { highWaterMark: 0 });
  return { stream, seen };
}
async function read(...pieces: string[]) {
  const events = [];
  for await (const event of readEvents(body(pieces.map(bytes)).stream)) events.push([event.name, event.data]);
  return events;
}

test("events have a name and their data", async () => {
  assert.deepEqual(await read('event: token\ndata: {"text":"a"}\n\nevent: final\ndata: {}\n\n'), [["token", '{"text":"a"}'], ["final", "{}"]]);
  assert.deepEqual(await read("data: one\ndata: two\n\n"), [["message", "one\ntwo"]]);
});

test("pieces are cut anywhere, also inside a line end and inside a letter", async () => {
  const text = 'event: token\r\ndata: {"text":"धारा ३०२ – “qatl”"}\r\n\r\nevent: final\r\ndata: 1\r\n\r\n';
  const whole = bytes(text);
  const expected = [["token", '{"text":"धारा ३०२ – “qatl”"}'], ["final", "1"]];
  for (let size = 1; size < whole.length; size++) {
    const pieces = Array.from({ length: Math.ceil(whole.length / size) }, (_, index) => whole.slice(index * size, (index + 1) * size));
    const events = [];
    for await (const event of readEvents(body(pieces).stream)) events.push([event.name, event.data]);
    assert.deepEqual(events, expected, `pieces of ${size} bytes`);
  }
});

test("comments, other fields and events without data are nothing", async () => {
  assert.deepEqual(await read(": ping\n\n", "id: 7\nretry: 100\n\n", "event: token\n\n", "data:x\n\n", "data\n\n"), [["message", "x"], ["message", ""]]);
});

test("line ends of every kind, and one space after the colon", async () => {
  assert.deepEqual(await read("\uFEFFevent: a\rdata:  two spaces\r\rdata: b: c\n\n"), [["a", " two spaces"], ["message", "b: c"]]);
});

test("an event that was cut off is not an event", async () => {
  assert.deepEqual(await read("data: whole\n\nevent: final\ndata: {\"te"), [["message", "whole"]]);
  assert.deepEqual(await read("data: whole\n\ndata: no empty line\n"), [["message", "whole"]]);
});

test("a connection that breaks is an error, and a reader who leaves ends the request", async () => {
  const broken = readEvents(body([bytes("data: 1\n\n")], "break").stream);
  assert.equal((await broken.next()).value?.data, "1");
  await assert.rejects(broken.next(), TypeError);

  const { stream, seen } = body([bytes("data: 1\n\n"), bytes("data: 2\n\n")]);
  for await (const event of readEvents(stream)) if (event.data === "1") break;
  assert.ok(seen.left);
});
