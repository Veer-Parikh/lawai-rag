import assert from "node:assert/strict";
import { test } from "node:test";
import type { TimelineEvent } from "../api.ts";
import { cleaned, standingOf } from "./standing.ts";

const TODAY = "2026-12-24";
const event = (kind: string, code: string): TimelineEvent => ({ date: "2018-09-27", kind, title: "", detail: "", code, section: "497", instrument: null, url: null, document_id: null });
const ipc = (section: string) => ({ code: "IPC", section }) as const;
const COPY = "Rep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31.";

test("a section in force says for which day, and that the list of rulings has gaps", () => {
  assert.deepEqual(standingOf({ status: "in_force", status_notes: [], gone: null, events: [] }, ipc("302"), "2020-01-01", TODAY), {
    sign: "full", day: "On 1 January 2020", title: "in force", reasons: [], limit: "The list of court rulings kept here is not complete: it has none on IPC 302.",
  });
  assert.equal(standingOf({ status: "in_force", status_notes: [], gone: null, events: [event("struck_down", "IPC")] }, { code: "BNS", section: "104" }, TODAY, TODAY).limit.endsWith("BNS 104."), true, "a ruling on the old section is none on the new one");
});

test("a ruling is told with the status, and a section that was only narrowed stays in force", () => {
  const struck = standingOf({ status: "struck_down", status_notes: ["Struck down by the Supreme Court on 2018-09-27 (Joseph Shine v. Union of India)."], gone: null, events: [event("struck_down", "IPC")] }, ipc("497"), "2020-01-01", TODAY);
  assert.deepEqual([struck.sign, struck.title, struck.reasons, struck.limit], ["crossed", "struck down", ["Struck down by the Supreme Court on 27 September 2018 (Joseph Shine v. Union of India)."], ""]);
  const narrowed = standingOf({ status: "in_force", status_notes: ["Narrowed by the Supreme Court on 2018-09-06 (Navtej Singh Johar v. Union of India). It no longer covers consensual sexual acts of adults in private."], gone: null, events: [event("narrowed", "IPC")] }, ipc("377"), "2020-01-01", TODAY);
  assert.deepEqual([narrowed.sign, narrowed.title, narrowed.limit], ["half", "in force, but narrowed", ""]);
});

test("a section that was gone before its Act is not said to be in force", () => {
  const note = `The official copy says: \u201c${COPY}\u201d From which day is not recorded here: its status on 2020-01-01 is unknown.`;
  const then = standingOf({ status: "undated", status_notes: [note], gone: COPY, events: [] }, ipc("161"), "2020-01-01", TODAY);
  assert.deepEqual([then.sign, `${then.day}: ${then.title}`, then.reasons], ["asking", "On 1 January 2020: not known", [`The official copy says: \u201c${COPY}\u201d From which day is not recorded here.`]]);
  assert.equal(standingOf({ status: "repealed", status_notes: [`The official copy says: \u201c${COPY}\u201d`], gone: COPY, events: [] }, ipc("161"), TODAY, TODAY).day, "Today, 24 December 2026");
  assert.deepEqual(standingOf({ status: "undated", status_notes: [note], gone: COPY, events: [] }, ipc("165A"), "2020-01-01", TODAY).reasons.length, 1, "a letter does not hide what the copy says");
});

test("a section with a letter was in force only if it had been inserted by then", () => {
  const { title, day, reasons } = standingOf({ status: "undated", status_notes: ["Inserted into the IPC later, on a date not recorded here: its status on 2020-01-01 is unknown."], gone: null, events: [] }, ipc("498A"), "2020-01-01", TODAY);
  assert.deepEqual([title, day, reasons], ["not known", "On 1 January 2020", ["It was in force if it had been inserted by then."]]);
});

test("the words of the copy lose only what the print put between them", () => {
  assert.equal(cleaned("The official copy says: \u201cRep., ibid. IndiaCode\u201d"), "The official copy says: \u201cRep., ibid.\u201d");
  assert.equal(cleaned("\u201cRep. by Act 3 of 1925, s. 2 and Sch. CHAPTER XX OF OFFENCES RELATING TO MARRIAGE\u201d"), "\u201cRep. by Act 3 of 1925, s. 2 and Sch.\u201d");
  assert.equal(cleaned(COPY), COPY);
});
