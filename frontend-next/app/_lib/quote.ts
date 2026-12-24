// Finds the words that a citation quotes in the text of its source, so they can be highlighted there.

import type { Mark, Range } from "./bare-act.ts";

const FOLD: Record<string, string> = { "“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "―": "-", "⎯": "-" };

/** The text without spaces, and where each of its characters stood. */
function squeeze(text: string): { text: string; at: number[] } {
  const at: number[] = [];
  let result = "";
  for (let i = 0; i < text.length; i++) {
    if (/\s/.test(text[i])) continue;
    result += FOLD[text[i]] ?? text[i];
    at.push(i);
  }
  return { text: result, at };
}

/** Empty when the words are not there: the quote is then shown beside the text, never forced onto it (rule R4). */
export function locateQuote(text: string, quote: string): Mark[] {
  const source = squeeze(text);
  const marks: Mark[] = [];
  let from = 0;
  for (const part of quote.split("…")) {
    const wanted = squeeze(part).text;
    if (wanted.length < 3) continue;
    const found = source.text.indexOf(wanted, from);
    if (found < 0) return [];
    from = found + wanted.length;
    marks.push({ kind: "mark", start: source.at[found], end: source.at[from - 1] + 1 });
  }
  return marks;
}

/**
 * Whether one of these texts has the words of a quotation, apart from capitals, spaces and the stop at its end. The watermark of India Code can stand
 * between the words of a section.
 */
export function quotedIn(texts: readonly string[]): (words: string) => boolean {
  const plain = (text: string) => squeeze(text.replace(/\bIndiaCode\b/g, "")).text.toLowerCase();
  const sources = texts.map(plain);
  return (words) => {
    const parts = words.split(/…|\.\.\./).map((part) => plain(part).replace(/[.,;:]+$/, "")).filter(Boolean);
    return parts.length > 0 && sources.some((source) => parts.reduce((from, part) => (from < 0 ? from : source.indexOf(part, from)), 0) >= 0);
  };
}

/** Where a sentence may start: after a stop and a space, at a capital letter, a number or a quotation mark. */
const SENTENCE = /(?<=[.!?;:][”"’)\]]?\s)(?=[“"‘(\[]?[A-Z0-9])/g;

/**
 * The marked words with something of what stands around them, from the start of a sentence to the end of one where that
 * is near. Without marks, the beginning of the text.
 */
export function excerpt(text: string, marks: readonly Mark[], around = 240): Range {
  if (text.length <= around * 3) return { start: 0, end: text.length };
  const [first, last] = marks.length ? [marks[0].start, marks[marks.length - 1].end] : [0, around * 2];
  const starts = [0, ...[...text.matchAll(SENTENCE)].map((found) => found.index)];
  const word = (at: number) => (at <= 0 ? 0 : at + (/^\S*\s*/.exec(text.slice(at))?.[0].length ?? 0));
  const start = starts.find((at) => at >= first - around && at <= first) ?? word(first - around);
  const end = [...starts, text.length].reverse().find((at) => at >= last && at <= last + around) ?? word(last + around);
  // A few words more are not worth a button.
  return { start: start < 60 ? 0 : Math.min(start, first), end: text.length - end < 60 ? text.length : end };
}
