// Which texts belong together when a section is compared with its counterpart. The crosswalk decides this, never the
// wording: BNS 318 took in four sections of the IPC, so words that come from IPC 415 are not "new" beside IPC 420.

import { layoutProvision, type Range } from "./bare-act.ts";
import { ACT } from "./acts.ts";
import { baseSection, compareSections, type Mapping, newSide, oldSide, refKey, sameSection, type SectionRef } from "./sections.ts";

export type Other = {
  ref: SectionRef;
  /** The sub-sections that belong in the comparison, "(4)" or "(1)(d)"; null for the whole section. */
  clauses: string[] | null;
};

export type Pairing = {
  of: SectionRef;
  others: Other[];
  /** Further sections on the side of `of` that went into the same text. Their words are not new either. */
  company: SectionRef[];
};

const clauseOf = (section: string) => section.replace(/\s+/g, "").slice(baseSection(section).length);
const whole = (ref: SectionRef): SectionRef => ({ code: ref.code, section: baseSection(ref.section) });

export function pairingOf(rows: readonly Mapping[], of: SectionRef): Pairing {
  const [near, far] = ACT[of.code].era === "old" ? [oldSide, newSide] : [newSide, oldSide];
  const mine = rows.filter((row) => sameSection(near(row), of) && far(row));
  const sections = [...new Map(mine.map((row) => [refKey(far(row)!), whole(far(row)!)])).values()].sort((a, b) => compareSections(a.section, b.section));
  const company = new Map<string, SectionRef>();

  const others = sections.map((ref): Other => {
    const inside = rows.filter((row) => sameSection(far(row), ref));
    const named = new Set(inside.filter((row) => sameSection(near(row), of)).map((row) => clauseOf(far(row)!.section)));
    const others = inside.filter((row) => near(row) && !sameSection(near(row), of));
    const everything = named.has("");
    for (const row of others) {
      const clause = clauseOf(far(row)!.section);
      if (everything || clause === "" || named.has(clause)) company.set(refKey(near(row)!), whole(near(row)!));
    }
    // The rest of the section came from elsewhere. What the table calls new did not, so it stays in.
    if (everything || others.every((row) => named.has(clauseOf(far(row)!.section)))) return { ref, clauses: null };
    const fresh = inside.filter((row) => !near(row)).map((row) => clauseOf(far(row)!.section));
    return { ref, clauses: [...new Set([...named, ...fresh])].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })) };
  });

  return { of, others, company: [...company.values()].sort((a, b) => compareSections(a.section, b.section)) };
}

/** Where sub-section "(4)" or clause "(1)(d)" stands in a section, with everything that hangs from it. */
export function clauseRange(text: string, clause: string, end = text.length): Range | null {
  const blocks = layoutProvision(text, end);
  let range: Range = { start: 0, end };
  let from = 0;
  for (const label of clause.match(/\([^)]+\)/g) ?? []) {
    const at = blocks.findIndex(
      (block, index) => index >= from && block.start >= range.start && block.start < range.end && block.kind === "item" && !!block.label && text.slice(block.label.start, block.label.end) === label,
    );
    if (at < 0) return null;
    const next = blocks.find((block, index) => index > at && block.kind === "item" && block.depth <= blocks[at].depth);
    range = { start: blocks[at].start, end: Math.min(next?.start ?? end, range.end) };
    from = at + 1;
  }
  return range;
}

/** The places of several clauses, in the order of the text. Null when one of them cannot be found: nothing is guessed. */
export function clauseRanges(text: string, clauses: readonly string[], end = text.length): Range[] | null {
  const ranges = clauses.map((clause) => clauseRange(text, clause, end));
  if (ranges.some((range) => !range)) return null;
  return (ranges as Range[]).sort((a, b) => a.start - b.start).filter((range, index, all) => index === 0 || range.start >= all[index - 1].end);
}
