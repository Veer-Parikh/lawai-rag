// What each search found on its own, side by side: for whoever wants to see why a passage was shown and another was not.

import type { Candidate } from "../api.ts";
import { ACT, isCode } from "./acts.ts";
import { longDate } from "./dates.ts";
import { ACTS_COVERED } from "./filters.ts";

const PARA: Record<string, string> = { p: "para", pg: "page" };

/** "sc:2024_1_114_139:pg2" as "[2024] 1 S.C.R. 114, page 2". What has another form keeps the name the service gave it. */
export function placeName(anchor: string): string {
  const statute = /^act:([^:]+):([sa])(\d.*)$/.exec(anchor);
  if (statute) {
    const [, act, kind, place] = statute;
    if (isCode(act)) return `${ACT[act].spoken} ${place}`;
    return `${ACTS_COVERED.find(({ code }) => code === act)?.label ?? act}, ${kind === "a" ? "Article" : "s."} ${place}`;
  }
  const supreme = /^sc:(\d{4})_(\d+)_(\d+)_\d+:(pg?)(\d+)$/.exec(anchor);
  if (supreme) return `[${supreme[1]}] ${supreme[2]} S.C.R. ${supreme[3]}, ${PARA[supreme[4]]} ${supreme[5]}`;
  const delhi = /^hc:7_26:[^:]*_(\d{4}-\d{2}-\d{2}):(pg?)(\d+)$/.exec(anchor);
  if (delhi) return `Delhi High Court, ${longDate(delhi[1])}, ${PARA[delhi[2]]} ${delhi[3]}`;
  const report = /^doc:lci:report-(\d+)(?:-part-(\d+))?:p(\d+)$/.exec(anchor);
  if (report) return `Law Commission report ${report[1]}${report[2] ? `, part ${report[2]}` : ""}, page ${report[3]}`;
  return anchor;
}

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
