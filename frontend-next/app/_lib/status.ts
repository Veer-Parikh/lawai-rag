// How a status is named and which sign stands beside the name (_components/Sign.tsx). The status itself always comes from
// the API.

import type { Found, LegalStatus, Relation } from "../api.ts";
import { longDate } from "./dates.ts";
import { pointsOf } from "./written.ts";

export type Sign =
  | "full" | "half" | "open" | "dashed" | "barred" | "crossed" | "asking" // a state
  | "square" | "frame" // a kind of source; also a section that was reworded, or kept
  | "added" | "gone"; // a section that is new, or was dropped
type Label = { label: string; sign: Sign };

const STATUS: Record<LegalStatus, Label> = {
  in_force: { label: "In force", sign: "full" },
  partly_in_force: { label: "Partly in force", sign: "half" },
  not_in_force: { label: "Not brought into force", sign: "dashed" },
  not_yet_in_force: { label: "Not yet in force", sign: "dashed" },
  repealed: { label: "Repealed", sign: "barred" },
  struck_down: { label: "Struck down", sign: "crossed" },
  undated: { label: "Dates not recorded", sign: "asking" },
  superseded: { label: "Superseded", sign: "barred" },
  notified: { label: "Notified", sign: "open" },
  enacted: { label: "Enacted", sign: "open" },
  consolidated_text: { label: "Consolidated text, no dated versions", sign: "frame" },
  notification: { label: "Gazette notification", sign: "square" },
  judgment: { label: "Judgment", sign: "square" },
  explanatory: { label: "Explanatory, not the law", sign: "frame" },
};

/** A status this page does not know is shown by its own name, never as one it does know. */
export function statusLabel(status: string | null | undefined): Label {
  if (!status) return { label: "Status not known", sign: "asking" };
  return STATUS[status as LegalStatus] ?? { label: status.replace(/_/g, " ").replace(/^./, (first) => first.toUpperCase()), sign: "asking" };
}

/** "On 1 January 2025: repealed". A status without its day is read as the one of today (rule R2), and "repealed on" names the day of the repeal. */
export function statusOn(status: string | null | undefined, asOf: string | null | undefined): string {
  const { label } = statusLabel(status);
  return asOf && status !== "consolidated_text" ? `On ${longDate(asOf)}: ${label.replace(/^./, (first) => first.toLowerCase())}` : label;
}

const WITHDRAWN = new Set(["repealed", "struck_down", "not_in_force", "not_yet_in_force"]);

/** Law that does not apply on the date asked is printed on concrete. */
export const isWithdrawn = (status: string | null | undefined) => !!status && WITHDRAWN.has(status);

export const RELATION: Record<Relation, Label> = {
  equivalent: { label: "Equivalent", sign: "frame" },
  modified: { label: "Modified", sign: "square" },
  omitted: { label: "Not carried over", sign: "gone" },
  new: { label: "New", sign: "added" },
};

const AUTHORITY: Record<string, string> = {
  gazette: "Gazette of India",
  india_code: "India Code",
  explanatory: "Explanatory material",
  judgment: "Supreme Court of India",
  supreme_court: "Supreme Court of India",
  mha: "Ministry of Home Affairs",
};

export const authorityName = (authority: string | null | undefined) => (authority ? (AUTHORITY[authority] ?? authority.replace(/_/g, " ")) : "");

// ── How far a result can be relied on ────────────────────────────────────────

export type Verdict = {
  state: "supported" | "incomplete" | "withheld" | "abstained" | "clarify" | "refused";
  title: string;
  detail: string;
  sign: Sign;
};

/** Shown above every result (rule R3). It speaks of the evidence that was found, never of legal certainty (rule R4). */
export function verdict(found: Pick<Found, "route" | "gate" | "evidence" | "answer" | "written">): Verdict {
  const { route, gate, evidence, answer, written } = found;
  if (route === "clarify") return { state: "clarify", title: "One detail is missing", detail: "", sign: "asking" };
  if (route === "refuse" || written?.state === "refused") return { state: "refused", title: "Outside what this tool covers", detail: written?.text ?? "", sign: "crossed" };
  // What the records say stands on its own: they know the day a law began, even if there was no text to find for the day asked.
  if (!answer && (gate.tier === "LOW" || evidence.length === 0)) {
    return {
      state: "abstained",
      title: "Not enough evidence to answer",
      detail: evidence.length ? "What was found is among the sources, so that you can judge it. Do not rely on it for this question." : "",
      sign: "open",
    };
  }
  if (!answer && written?.state === "abstained") {
    return { state: "abstained", title: "The sources do not answer this question", detail: "They were read, and are here so that you can judge them yourself.", sign: "open" };
  }
  if (!answer && written?.state === "withheld") {
    return { state: "withheld", title: "The answer was withheld", detail: "What was written could not be confirmed from the sources, so it is not shown. These are the passages it was written from.", sign: "barred" };
  }
  const said = answer || written;
  if (pointsOf(found).length === 0 && (gate.tier === "HIGH" || (answer && gate.reasons.length > 0))) {
    return said
      ? { state: "supported", title: "Supported by its sources", detail: "", sign: "full" }
      : { state: "supported", title: "These passages match the question well", detail: "Read them before you rely on them.", sign: "full" };
  }
  return { state: "incomplete", title: said ? "Supported, with points to check" : "These passages match, with points to check", detail: "", sign: "half" };
}

/** Whether the sources bear on the question. Then they are quoted, and named where only the names have room. */
export const bears = ({ state }: Verdict) => state === "supported" || state === "incomplete" || state === "withheld";
