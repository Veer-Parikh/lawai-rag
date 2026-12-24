// Sections as people type them, and what the crosswalk says about them.

import { ACT, CODES, type Code, isCode } from "./acts.ts";
import { groupBy } from "./compat.ts";

export type SectionRef = { code: Code; section: string };

/** The crosswalk fields that these functions read; `CrosswalkRow` of the API client has them. */
export type Mapping = {
  id: string;
  from_code: string | null;
  from_section: string | null;
  from_heading: string | null;
  to_code: string | null;
  to_section: string | null;
  to_heading: string | null;
  relation: "equivalent" | "modified" | "omitted" | "new";
  note: string;
  verified: boolean;
};

export type SectionEntry = SectionRef & { heading: string };

export type SectionQuery = { code: Code | null; section: string | null; clause: string; words: string };

// ── Reading what was typed ───────────────────────────────────────────────────

const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/ /g, "\\s+");

const ALIASES = CODES.flatMap((code) => ACT[code].aliases.map((alias) => ({ code, alias }))).sort(
  (a, b) => b.alias.length - a.alias.length,
);
const ALIAS = new RegExp(`(?<![a-z.])(${ALIASES.map(({ alias }) => escape(alias)).join("|")})(?![a-z])`, "i");
const NUMBER = /(?<![\d.])(\d{1,3})(?!\d)(?:\s*-?\s*([a-z]{1,2})(?![a-z]))?((?:\s*\(\s*[0-9a-z]{1,4}\s*\))*)/i;
const FILLER = /\b(?:u\/s|r\/w|under|sections?|sec|ss?|of|the|in|and|act|code)\b\.?/gi;

/** "u/s 498-A IPC", "bns 103(2)" and "dowry death" as an Act, a section, a clause and other words. */
export function parseSection(input: string): SectionQuery {
  let text = input.normalize("NFKC").replace(/\s+/g, " ").trim();
  let code: Code | null = null;
  const named = ALIAS.exec(text);
  if (named) {
    const typed = named[1].replace(/\s+/g, " ").toLowerCase();
    code = ALIASES.find(({ alias }) => alias === typed)?.code ?? null;
    text = `${text.slice(0, named.index)} ${text.slice(named.index + named[0].length)}`;
  }
  const number = NUMBER.exec(text);
  if (!number) return { code, section: null, clause: "", words: text.replace(FILLER, " ").replace(/\s+/g, " ").trim() };
  text = `${text.slice(0, number.index)} ${text.slice(number.index + number[0].length)}`;
  return {
    code,
    section: `${Number(number[1])}${(number[2] ?? "").toUpperCase()}`,
    clause: number[3].replace(/\s+/g, ""),
    words: text.replace(FILLER, " ").replace(/[\s,.;:-]+/g, " ").trim(),
  };
}

/** "What does section 302 say?" with its Act: "What does section 302 IPC say?" */
export function nameAct(question: string, code: Code): string {
  const number = NUMBER.exec(question);
  return number ? `${question.slice(0, number.index + number[0].length)} ${code}${question.slice(number.index + number[0].length)}` : `${question} ${code}`;
}

/** "103(2)" is part of section "103". */
export const baseSection = (section: string) => section.replace(/\s*\(.*$/, "").trim().toUpperCase();

/** 65, 65A, 65B, 66: numbers first, then the letters of sections inserted later. */
export function compareSections(a: string, b: string): number {
  const [x, y] = [a, b].map((section) => /^(\d+)\s*([A-Za-z]*)(.*)$/.exec(section.trim()) ?? [section, "0", section, ""]);
  return Number(x[1]) - Number(y[1]) || x[2].localeCompare(y[2]) || x[3].localeCompare(y[3], undefined, { numeric: true });
}

export const refText = ({ code, section }: SectionRef) => `${code} ${section}`;
export const refKey = ({ code, section }: SectionRef) => `${code}:${baseSection(section)}`;
export const sameSection = (a: SectionRef | null, b: SectionRef | null) => !!a && !!b && refKey(a) === refKey(b);

/** The page of a section. Sections may stand in an address; the words of a question may not (rule R5). */
export const sectionHref = ({ code, section }: SectionRef, on?: string | null) => `/law/${code}/${baseSection(section)}${on ? `?on=${on}` : ""}`;

/** The same section among all the others of its Act. */
export const codesHref = ({ code, section }: SectionRef) => `/codes?${new URLSearchParams({ code, section: baseSection(section) })}`;

/** "85, 86 and 2 more" */
export function listSections(sections: string[], limit = 4): string {
  if (sections.length <= limit) {
    return sections.length < 2 ? (sections[0] ?? "") : `${sections.slice(0, -1).join(", ")} and ${sections[sections.length - 1]}`;
  }
  return `${sections.slice(0, limit - 1).join(", ")} and ${sections.length - limit + 1} more`;
}

/** A letter after the number means that an amendment put the section in after the Act was passed. */
export const insertedLater = ({ code, section }: SectionRef) => ACT[code].era === "old" && /^\d+[A-Z]/i.test(section);

// ── What the crosswalk says ──────────────────────────────────────────────────

export type Counterparts = {
  of: SectionRef;
  era: "old" | "new";
  /** The matching provisions on the other side, with their clause: BNS 103(1). */
  refs: SectionRef[];
  /** The same, one entry per section: BNS 103. */
  sections: SectionRef[];
  rows: Mapping[];
  /** An old section that no new section carries on, or a new section without a predecessor. */
  alone: boolean;
  /** The table lists several sections together and does not say which became which. */
  grouped: boolean;
};

/** Mirrors GROUPED in src/bharat_law/legal/crosswalk.py. */
export const isGrouped = (row: Pick<Mapping, "note">) => row.note.startsWith("Grouped in source");

const side = (row: Mapping, end: "from" | "to"): SectionRef | null => {
  const [code, section] = end === "from" ? [row.from_code, row.from_section] : [row.to_code, row.to_section];
  return isCode(code) && section ? { code, section } : null;
};

export const oldSide = (row: Mapping) => side(row, "from");
export const newSide = (row: Mapping) => side(row, "to");

/** Null when the crosswalk does not name the section at all, which is not the same as "omitted". */
export function counterparts(rows: readonly Mapping[], of: SectionRef): Counterparts | null {
  const era = ACT[of.code].era;
  const [here, there] = era === "old" ? [oldSide, newSide] : [newSide, oldSide];
  const matching = rows.filter((row) => sameSection(here(row), of));
  if (matching.length === 0) return null;
  const unique = new Map<string, SectionRef>();
  for (const row of matching) {
    const ref = there(row);
    if (ref) unique.set(refText(ref), ref);
  }
  const refs = [...unique.values()].sort((a, b) => compareSections(a.section, b.section));
  const sections = [...new Map(refs.map((ref) => [refKey(ref), { code: ref.code, section: baseSection(ref.section) }])).values()];
  return { of, era, refs, sections, rows: matching, alone: refs.length === 0, grouped: matching.some(isGrouped) };
}

/** One line of the crosswalk: a single row, or all rows of a group, which say only "these became those". */
export type Entry<Row extends Mapping = Mapping> = { id: string; old: SectionRef[]; fresh: SectionRef[]; rows: Row[]; grouped: boolean };

export function crosswalkEntries<Row extends Mapping>(rows: readonly Row[]): Entry<Row>[] {
  const entries: Entry<Row>[] = [];
  const known = new Map<string, Entry<Row>>();
  const add = (list: SectionRef[], ref: SectionRef | null) => {
    if (ref && !list.some((other) => refText(other) === refText(ref))) list.push(ref);
  };
  for (const row of rows) {
    const [old, fresh] = [oldSide(row), newSide(row)];
    const keys = isGrouped(row) && old && fresh ? [refText(old), refText(fresh)] : [];
    let entry = keys.map((key) => known.get(key)).find(Boolean);
    if (!entry) {
      entry = { id: row.id, old: [], fresh: [], rows: [], grouped: keys.length > 0 };
      entries.push(entry);
    }
    entry.rows.push(row);
    add(entry.old, old);
    add(entry.fresh, fresh);
    for (const key of keys) known.set(key, entry);
  }
  for (const { old, fresh, grouped } of entries) {
    if (grouped) for (const list of [old, fresh]) list.sort((a, b) => compareSections(a.section, b.section));
  }
  return entries;
}

/** Whether an entry has what was typed: a section on the side of its Act (on either side without one), and all the words. */
export function entryMatches({ old, fresh, rows }: Entry, { code, section, clause, words: typed }: SectionQuery): boolean {
  const refs = [...old, ...fresh].filter((ref) => !code || ref.code === code);
  if (refs.length === 0) return false;
  if (section) {
    const has = (ref: SectionRef) => {
      const base = baseSection(ref.section);
      return clause ? base === section && (ref.section === base || ref.section.startsWith(`${base}${clause}`)) : base.startsWith(section);
    };
    if (!refs.some(has)) return false;
  }
  const wanted = words(typed);
  if (wanted.length === 0) return true;
  const said = words(rows.slice(0, 1).flatMap((row) => [row.from_heading, row.to_heading, row.note]).join(" "));
  return wanted.every((word) => said.some((other) => other.startsWith(word)));
}

/** "308(1) to (7)", "8 and 8(3)", "326, 327 and 328": sections of one Act, with neighbouring sub-sections drawn together. */
export function rangeText(refs: readonly SectionRef[], limit = 4): string {
  const parts: string[] = [];
  for (const [section, clauses] of groupBy(refs, (ref) => baseSection(ref.section))) {
    const numbers = clauses.map((ref) => /^\((\d+)\)$/.exec(ref.section.slice(section.length))?.[1]).map(Number);
    const run = numbers.length > 2 && numbers.every((number, index) => index === 0 || number === numbers[index - 1] + 1);
    parts.push(...(run ? [`${section}(${numbers[0]}) to (${numbers[numbers.length - 1]})`] : clauses.map((ref) => ref.section)));
  }
  return listSections(parts, limit);
}

/** What the table notes about a row, unless it only repeats the relation. */
export function rowNote({ note }: Pick<Mapping, "note">): string {
  const text = note.trim().replace(/^Grouped in source:[^.]*\.\s*/, "").replace(/^(?:New|Altered) [Pp]rovision\s+(?=[A-Z[‘“])/, "");
  return /^(?:no change|deleted|omitted|new(?: provision)?)?\.?$/i.test(text) ? "" : text;
}

// ── Finding a section while typing ───────────────────────────────────────────

const plain = (text: string) => text.replace(/\s*\[[^\]]*\]\s*$/, "").trim();

/** Every section the crosswalk names, with its own heading, in the order of the Acts. */
export function sectionIndex(rows: readonly Mapping[]): SectionEntry[] {
  const best = new Map<string, SectionEntry & { clause: string }>();
  for (const row of rows) {
    for (const [ref, heading] of [[oldSide(row), row.from_heading], [newSide(row), row.to_heading]] as const) {
      if (!ref) continue;
      const clause = ref.section.slice(baseSection(ref.section).length);
      const known = best.get(refKey(ref));
      // The heading of the whole section, or of its first clause, names it best.
      if (known && (known.heading || !heading) && known.clause.localeCompare(clause, undefined, { numeric: true }) <= 0) continue;
      best.set(refKey(ref), { code: ref.code, section: baseSection(ref.section), heading: plain(heading ?? known?.heading ?? ""), clause });
    }
  }
  return [...best.values()]
    .sort((a, b) => CODES.indexOf(a.code) - CODES.indexOf(b.code) || compareSections(a.section, b.section))
    .map(({ code, section, heading }) => ({ code, section, heading }));
}

const words = (text: string) => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];

/** Sections that match what was typed, best first. A bare "302" names four Acts, so all four are offered: never guess one. */
export function suggest(index: readonly SectionEntry[], input: string, limit = 8): SectionEntry[] {
  const query = parseSection(input);
  const inAct = query.code ? index.filter((entry) => entry.code === query.code) : index;
  if (query.section) {
    const typed = query.section;
    const exact = inAct.filter((entry) => entry.section === typed);
    const longer = inAct.filter((entry) => entry.section !== typed && entry.section.startsWith(typed));
    return [...exact, ...longer].slice(0, limit);
  }
  const wanted = words(query.words);
  if (wanted.length === 0) return query.code ? inAct.slice(0, limit) : [];
  return inAct
    .map((entry) => {
      const heading = words(entry.heading);
      const places = wanted.map((word) => heading.findIndex((other) => other.startsWith(word)));
      return { entry, found: places.every((place) => place >= 0), score: Math.min(...places) + heading.length / 100 };
    })
    .filter(({ found }) => found)
    .sort((a, b) => a.score - b.score)
    .slice(0, limit)
    .map(({ entry }) => entry);
}
