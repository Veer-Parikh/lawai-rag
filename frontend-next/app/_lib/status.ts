// How a status is named and which signal colour stands beside the name. The status itself always comes from the API.

import type { LegalStatus, Relation, SearchResponse } from "../api.ts";

export type Tone = "ok" | "warn" | "bad" | "ink" | "muted";
type Label = { label: string; tone: Tone };

const STATUS: Record<LegalStatus, Label> = {
  in_force: { label: "In force", tone: "ok" },
  partly_in_force: { label: "Partly in force", tone: "warn" },
  not_in_force: { label: "Not brought into force", tone: "warn" },
  not_yet_in_force: { label: "Not yet in force", tone: "warn" },
  repealed: { label: "Repealed", tone: "bad" },
  struck_down: { label: "Struck down", tone: "bad" },
  undated: { label: "Dates not recorded", tone: "warn" },
  superseded: { label: "Superseded", tone: "warn" },
  notified: { label: "Notified", tone: "ink" },
  enacted: { label: "Enacted", tone: "ink" },
  consolidated_text: { label: "Consolidated text, no dated versions", tone: "muted" },
  notification: { label: "Gazette notification", tone: "ink" },
  judgment: { label: "Judgment", tone: "ink" },
  explanatory: { label: "Explanatory, not the law", tone: "muted" },
};

/** A status this page does not know is shown by its own name, never as one it does know. */
export function statusLabel(status: string | null | undefined): Label {
  if (!status) return { label: "Status not known", tone: "muted" };
  return STATUS[status as LegalStatus] ?? { label: status.replace(/_/g, " ").replace(/^./, (first) => first.toUpperCase()), tone: "muted" };
}

const WITHDRAWN = new Set(["repealed", "struck_down", "not_in_force", "not_yet_in_force"]);

/** Law that does not apply on the date asked is printed on grey paper. */
export const isWithdrawn = (status: string | null | undefined) => !!status && WITHDRAWN.has(status);

export const RELATION: Record<Relation, Label> = {
  equivalent: { label: "Equivalent", tone: "ink" },
  modified: { label: "Modified", tone: "warn" },
  omitted: { label: "Not carried over", tone: "bad" },
  new: { label: "New", tone: "ok" },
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
  state: "supported" | "incomplete" | "abstained" | "clarify" | "refused";
  title: string;
  detail: string;
  tone: Tone;
};

/** Shown above every result (rule R3). It speaks of the evidence that was found, never of legal certainty (rule R4). */
export function verdict({ route, gate, evidence, answer }: Pick<SearchResponse, "route" | "gate" | "evidence" | "answer">): Verdict {
  if (route === "clarify") return { state: "clarify", title: "One detail is missing", detail: "", tone: "warn" };
  if (route === "refuse") return { state: "refused", title: "Outside what this tool covers", detail: "", tone: "muted" };
  if (gate.tier === "LOW" || (evidence.length === 0 && !answer)) {
    return {
      state: "abstained",
      title: "Not enough evidence to answer",
      detail: evidence.length ? "What was found is kept below so you can judge it. Do not rely on it for this question." : "",
      tone: "muted",
    };
  }
  if (gate.tier === "HIGH") {
    return {
      state: "supported",
      title: "Supported by the sources below",
      detail: answer ? "" : "These passages match the question well. Read them before you rely on them.",
      tone: "ok",
    };
  }
  return { state: "incomplete", title: "Supported, with points to check", detail: "", tone: "warn" };
}
