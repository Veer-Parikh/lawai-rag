// What the history of a section says about its status on a day. The status and the reasons for it come from the service, which
// gives them by the rule that a search uses; here they are only put into words.

import type { Timeline } from "../api.ts";
import { WATERMARK } from "./bare-act.ts";
import { longDate } from "./dates.ts";
import { readable } from "./evidence.ts";
import { insertedLater, refText, type SectionRef } from "./sections.ts";
import { type Sign, statusLabel } from "./status.ts";

export type Standing = {
  sign: Sign;
  /** "On 1 January 2020", before the status: "struck down on" would name the day of the ruling. */
  day: string;
  /** "struck down" */
  title: string;
  reasons: string[];
  /** What the service cannot know about a section that it calls in force (rule R3). */
  limit: string;
};

/** The words of the official copy without what its print put between them: the watermark, and the heading of the next chapter. */
export const cleaned = (text: string) => readable(text.replace(WATERMARK, "").replace(/\s+CHAPTER [IVXLC]+ [A-Z][A-Z ,]+(?=\u201d|$)/, ""));

export function standingOf({ status, status_notes: notes, gone, events }: Pick<Timeline, "status" | "status_notes" | "gone" | "events">, of: SectionRef, on: string, now: string): Standing {
  const { label, sign } = statusLabel(status);
  const applies = status === "in_force" || status === "partly_in_force";
  const ruled = events.some(({ kind, code }) => (kind === "struck_down" || kind === "narrowed") && code === of.code);
  const day = on === now ? `Today, ${longDate(on)}` : `On ${longDate(on)}`;
  const name = label.replace(/^./, (first) => first.toLowerCase());
  if (status === "undated") {
    const lettered = insertedLater(of) && !gone;
    return {
      sign, day, title: "not known", limit: "",
      reasons: lettered ? ["It was in force if it had been inserted by then."] : notes.map((note) => cleaned(note).replace(/: its status on [^:]+ is unknown\.$/, ".")),
    };
  }
  const narrowed = applies && notes.some((note) => note.startsWith("Narrowed "));
  return {
    sign: narrowed ? "half" : sign,
    day,
    title: narrowed ? `${name}, but narrowed` : name,
    reasons: notes.map(cleaned),
    limit: applies && !ruled ? `The list of court rulings kept here is not complete: it has none on ${refText(of)}.` : "",
  };
}
