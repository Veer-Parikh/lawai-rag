// What each search found on its own, side by side: for whoever wants to see why a passage was shown and another was not.

import type { Candidate, SearchResponse } from "../api.ts";
import { ACT, isCode } from "./acts.ts";
import { longDate } from "./dates.ts";
import { sectionOf } from "./evidence.ts";
import { actCovered } from "./filters.ts";
import { judgmentHref } from "./judgment.ts";
import { sectionHref } from "./sections.ts";

const PARA: Record<string, string> = { p: "para", pg: "page" };
/** What the service calls the parts of a section. They are counted in the order of the text. */
const PART: Record<string, string> = { prov: "proviso", expl: "explanation", exc: "exception", ill: "illustrations" };
/** An Act without its sections has pages only. */
const REST: Record<string, string> = { preamble: "preamble", sch: "schedules", sor: "reasons given for the Bill" };

/** "sc:2024_1_114_139:pg2" as "[2024] 1 S.C.R. 114, page 2", in the spelling of the citations. What has another form keeps the name the service gave it. */
export function placeName(anchor: string): string {
  const statute = /^act:([^:]+):([sa])(\d[^:]*)(?::(prov|expl|exc|ill)(\d+))?$/.exec(anchor);
  if (statute) {
    const [, act, kind, place, part, count] = statute;
    const inside = part ? `, ${PART[part]}${part === "ill" && count === "1" ? "" : ` ${count}`}` : "";
    if (isCode(act)) return `${ACT[act].spoken} ${place}${inside}`;
    return `${actCovered(act)?.label ?? act}, ${kind === "a" ? "Article" : "s."} ${place}${inside}`;
  }
  const rest = /^act:([^:]+):(preamble|sch|sor)(?::pg(\d+))?$/.exec(anchor);
  if (rest) {
    const [, act, what, page] = rest;
    return `${isCode(act) ? ACT[act].spoken : (actCovered(act)?.label ?? act)}, ${REST[what]}${page ? `, page ${page}` : ""}`;
  }
  const [, judgment = anchor, kind, passage] = /^(.+):(pg?)(\d+)$/.exec(anchor) ?? [];
  const at = kind ? `, ${PARA[kind]} ${passage}` : "";
  const supreme = /^sc:(S_)?(\d{4})_(\d+)_(\d+)_\d+$/.exec(judgment);
  if (supreme) return `[${supreme[2]}] ${supreme[1] ? "SUPP. " : ""}${supreme[3]} S.C.R. ${supreme[4]}${at}`;
  const delhi = /^hc:7_26:[^:]*_(\d{4}-\d{2}-\d{2})$/.exec(judgment);
  if (delhi) return `Delhi High Court, ${longDate(delhi[1])}${at}`;
  const report = /^doc:lci:report-(\d+)(?:-part-(\d+))?:p(\d+)$/.exec(anchor);
  if (report) return `Law Commission report ${report[1]}${report[2] ? `, part ${report[2]}` : ""}, page ${report[3]}`;
  return anchor;
}

/** The page of this site that shows the place, if there is one. */
export function placeHref(anchor: string | null): string | null {
  const section = sectionOf(anchor);
  return section ? sectionHref(section) : judgmentHref(anchor);
}

/** The question in the words that were searched: a follow-up was completed first. */
export const searchedAs = (sent: string, { plan }: Pick<SearchResponse, "plan">) => plan.steps.find(({ name }) => name === "rewrite")?.detail ?? sent;

/** The searches of the service in the order they are explained; a name it does not know comes last, as it is. */
const SEARCHES: Record<string, string> = {
  dense: "By meaning",
  bm25: "By words",
  statutes: "In the Acts",
  hybrid: "Both at once",
};
const ORDER = Object.keys(SEARCHES);

export type Placed = { key: string; anchor: string; places: (number | null)[] };
type Compared = {
  searches: { name: string; label: string; found: number }[];
  /** What went into the final ranking, best first. */
  rows: (Placed & { score: number })[];
  /** What a search found and the final ranking left out. */
  others: Placed[];
};

const keyOf = ({ anchor, doc_id }: Candidate) => `${doc_id} ${anchor}`;

/** A long section has several pieces in the index, and the best one counts: the lists begin with it. */
function unique(found: readonly Candidate[]): Candidate[] {
  const seen = new Set<string>();
  return found.filter((candidate) => !seen.has(keyOf(candidate)) && seen.add(keyOf(candidate)));
}

export function searchesOf(lists: Record<string, Candidate[]> | null, ranked: readonly Candidate[]): Compared {
  const known = Object.entries(lists ?? {})
    .filter(([, found]) => found.length > 0)
    .map(([name, found]) => ({ name, label: SEARCHES[name] ?? name, list: unique(found) }))
    .sort((a, b) => (ORDER.indexOf(a.name) + 1 || 99) - (ORDER.indexOf(b.name) + 1 || 99));
  const positions = known.map(({ list }) => new Map(list.map((candidate, index) => [keyOf(candidate), index + 1])));
  const placed = (candidate: Candidate): Placed => ({ key: keyOf(candidate), anchor: candidate.anchor, places: positions.map((places) => places.get(keyOf(candidate)) ?? null) });
  const rows = unique(ranked).map((candidate) => ({ ...placed(candidate), score: candidate.score }));
  const best = ({ places }: Placed) => Math.min(...places.map((place) => place ?? Infinity));
  const others = unique(known.flatMap(({ list }) => list))
    .map(placed)
    .filter(({ key }) => !rows.some((row) => row.key === key))
    .sort((a, b) => best(a) - best(b));
  return { searches: known.map(({ name, label, list }) => ({ name, label, found: list.length })), rows, others };
}
