import assert from "node:assert/strict";
import { test } from "node:test";
import { createSaver, type SaveState } from "./autosave.ts";

const away = new Error("The service is away.");

function field(id: string, send: (text: string) => Promise<unknown>) {
  const shown: { draft: string | null; state: SaveState }[] = [];
  const lost: unknown[] = [];
  const saver = createSaver(id);
  saver.use({ send, show: (draft, state) => shown.push({ draft, state }), lost: (error) => lost.push(error) });
  saver.open();
  return { saver, shown, lost, last: () => shown.at(-1) };
}

test("a note that cannot be saved when its page is left is announced and kept", async () => {
  const first = field("note-1", () => Promise.reject(away));
  first.saver.type("Ask for the post-mortem report.");
  await first.saver.leave();
  assert.deepEqual(first.lost, [away]);

  const sent: string[] = [];
  const again = field("note-1", async (text) => sent.push(text));
  assert.deepEqual(again.saver.start(), { draft: "Ask for the post-mortem report.", state: { error: away } });
  await again.saver.flush();
  assert.deepEqual(sent, ["Ask for the post-mortem report."]);
  assert.deepEqual(field("note-1", async () => {}).saver.start(), { draft: null, state: "idle" });
});

test("a save under way when the page is left is kept too if it fails", async () => {
  let fail: (error: Error) => void = () => {};
  const { saver, lost } = field("note-2", () => new Promise((_done, no) => { fail = no; }));
  saver.type("First");
  const saving = saver.flush();
  saver.type("First and second");
  const leaving = saver.leave();
  fail(away);
  await Promise.all([saving, leaving]);
  assert.equal(lost.length, 1);
  assert.equal(field("note-2", async () => {}).saver.start().draft, "First and second");
});

test("a failure on an open page is shown there, and nothing is announced as lost", async () => {
  const { saver, lost, last } = field("note-3", () => Promise.reject(away));
  saver.type("Text");
  await saver.flush();
  assert.deepEqual(last(), { draft: "Text", state: { error: away } });
  assert.deepEqual(lost, []);
});

test("what is typed while a save is under way is saved right after it", async () => {
  const sent: string[] = [];
  let go = () => {};
  const { saver, last } = field("note-4", (text) => { sent.push(text); return sent.length === 1 ? new Promise<void>((done) => { go = done; }) : Promise.resolve(); });
  saver.type("a");
  const saving = saver.flush();
  saver.type("ab");
  go();
  await saving;
  assert.deepEqual(sent, ["a", "ab"]);
  assert.deepEqual(last(), { draft: null, state: "saved" });
});

test("leaving a page where nothing was typed sends nothing", async () => {
  const sent: string[] = [];
  const { saver, lost } = field("note-5", async (text) => sent.push(text));
  await saver.leave();
  assert.deepEqual([sent, lost], [[], []]);
});
