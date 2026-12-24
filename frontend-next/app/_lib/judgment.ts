// A judgment to read: where a source opens it, how the lines of its PDF become paragraphs, and how it is cited.

import type { Judgment, JudgmentPassage } from "../api.ts";
import { ACT, isCode } from "./acts.ts";
import type { Range } from "./bare-act.ts";
import { longDate } from "./dates.ts";
import { caseName } from "./evidence.ts";
import { actCovered } from "./filters.ts";
import { locateQuote } from "./quote.ts";
import { baseSection, compareSections, type SectionRef } from "./sections.ts";

const JUDGMENT = /^((?:sc|hc):[A-Za-z0-9_:.-]+?)(?::(pg?\d+))?$/;

/** "sc:2024_1_114_139:p26" as the address of paragraph 26; null for what is not a judgment. */
export function judgmentHref(anchor: string | null | undefined): string | null {
  const [, id, place] = JUDGMENT.exec(anchor ?? "") ?? [];
  return id ? `/judgment/${id}${place ? `#${place}` : ""}` : null;
}

export const isJudgmentId = (value: string) => JUDGMENT.test(value) && value.length < 124;

// ── The quoted words ─────────────────────────────────────────────────────────

/** Which words brought the reader here. Kept in memory: the address of a page never says what was asked (rule R5). */
let pointed: { id: string; place: string; words: string } | null = null;

export function pointAt(anchor: string, words: string) {
  const [, id, place = ""] = JUDGMENT.exec(anchor) ?? [];
  pointed = id ? { id, place, words } : null;
}

/** Whoever goes to a paragraph by its number means that paragraph. */
export const forgetWords = () => void (pointed = null);

/** They say more exactly which place a source meant. */
export const wordsFor = (id: string, place: string) => (pointed?.id === id && pointed.place === place ? pointed.words : "");

/**
 * The passage that is meant. A source is named after the paragraph where its text begins, and the quoted words may stand
 * in a later one. The page before paragraph 1 can have two passages: the court's own words come before the editors'. In one judgment of a thousand the
 * index and this page do not agree where a paragraph begins, and only the words can tell.
 */
export function findPlace(passages: readonly JudgmentPassage[], place: string, words: string): number {
  const first = passages.findIndex(({ anchor }) => anchor === place);
  const quoted = words ? passages.findIndex(({ text }, index) => index >= first && locateQuote(text, words).length > 0) : -1;
  if (quoted >= 0 || first < 0) return quoted;
  const own = passages.findIndex(({ anchor, headnote }) => anchor === place && !headnote);
  return own < 0 ? first : own;
}

/** "paragraph 99" if the address names a place that the text does not have, so that the page can say so. */
export function missingPlace(passages: readonly JudgmentPassage[], place: string, words = ""): string {
  const [, kind, number] = /^(pg?)(\d+)$/.exec(place) ?? [];
  if (!kind || findPlace(passages, place, words) >= 0) return "";
  return `${kind === "p" ? "paragraph" : "page"} ${number}`;
}

// ── Lines and paragraphs ─────────────────────────────────────────────────────

/** "(a) the debt", "(ii) nothing", "1. The facts". */
const ITEM = /^[“"‘']?(?:\([a-z0-9]{1,4}\)|\d{1,2}\.|[•●▪])\s/i;
const BEFORE_ITEM = /(?:[.;:,–—-]["”’']?|\b(?:and|or))$/;
/** The signs that the High Court puts before the lines of its title page. */
const TITLE_SIGN = /^(?:[+*%]|\$~)\s?/;
const STARTS = /^[“"‘'([]?[A-Z0-9]/;
const isCapitals = (line: string) => /\p{Lu}.*\p{Lu}/u.test(line) && !/\p{Ll}/u.test(line);

function breaks(line: string, next: string, width: number): boolean {
  if (TITLE_SIGN.test(next)) return true;
  if (ITEM.test(next) && BEFORE_ITEM.test(line)) return true;
  const early = line.length < width * 0.72;
  if (isCapitals(line) || isCapitals(next)) return /^\p{Lu}/u.test(next) && (isCapitals(line) || early || /[.:)]$/.test(line));
  return early && STARTS.test(next);
}

/**
 * The PDF has lines, a page for reading has paragraphs. A line that ends early ends its paragraph; so does one before an item
 * of a list. The blocks are ranges of the text as it came, so no word can be lost, added or moved.
 */
export function layoutPassage(text: string): Range[] {
  if (!text.trim()) return [];
  const lines = [...text.matchAll(/[^\n]+/g)].filter(([line]) => line.trim()).map((found) => ({ start: found.index, words: found[0].trim() }));
  const lengths = lines.map(({ words }) => words.length).sort((a, b) => a - b);
  const width = lengths[Math.floor(lengths.length * 0.8)];
  const starts = [0, ...lines.slice(1).filter((line, index) => breaks(lines[index].words, line.words, width)).map(({ start }) => start)];
  return starts.map((start, index) => ({ start, end: starts[index + 1] ?? text.length }));
}

// ── Names and references ─────────────────────────────────────────────────────

/** Petitioner and respondent, or the one name of a case without two sides. */
export const partiesOf = (title: string): string[] => {
  const name = caseName(title);
  const at = name.indexOf(" v. ");
  return at < 0 ? [name] : [name.slice(0, at), name.slice(at + 4)];
};

/** As the service writes it in a result, with the paragraph if one is meant. */
export function citeCase({ title, court, citation, case_id: number, decided_on: decided }: Judgment, passage?: JudgmentPassage): string {
  const from = [court, longDate(decided)].filter(Boolean).join(", ");
  const place = !passage ? "" : passage.paragraph ? `, para ${passage.paragraph}` : `${passage.headnote ? ", headnote" : ""}, p. ${passage.page} of the PDF`;
  return `${[caseName(title), citation, number].filter(Boolean).join(", ")}${from && ` (${from})`}${place}`;
}

export type CitedAct = { code: string; title: string; articles: boolean; sections: { number: string; ref: SectionRef | null }[] };

/** "act:IPC:s304(1)" is a citation of section 304. The Act with the most sections comes first. */
export function citedByAct(anchors: readonly string[]): CitedAct[] {
  const acts = new Map<string, Set<string>>();
  let articles = "";
  for (const anchor of anchors) {
    const [, code, kind, place] = /^act:([^:]+):([as])(\d.*)$/.exec(anchor) ?? [];
    if (!code) continue;
    if (kind === "a") articles = code;
    acts.set(code, (acts.get(code) ?? new Set()).add(baseSection(place)));
  }
  return [...acts]
    .map(([code, numbers]) => ({
      code,
      title: actCovered(code)?.title ?? code,
      articles: code === articles,
      sections: [...numbers].sort(compareSections).map((number) => ({ number, ref: isCode(code) ? { code, section: number } : null })),
    }))
    .sort((a, b) => Number(b.code in ACT) - Number(a.code in ACT) || b.sections.length - a.sections.length);
}
