// Word-by-word comparison of two texts of the law. It compares wording and says nothing about effect.

import { WATERMARK, type Mark, type Range } from "./bare-act.ts";

type Token = Range & { key: string };

export type Op = { kind: "same" | "added" | "removed"; text: string };

export type Comparison = {
  /** What the new text drops, as places in the old one. */
  before: Mark[];
  /** What the new text adds, as places in the new one. */
  after: Mark[];
  /** Both texts in one, for reading as a redline. */
  ops: Op[];
  added: number;
  removed: number;
};

const MAX_CELLS = 12_000_000;

/** Punctuation, case, editors' brackets, stars and footnote numbers do not count as a change of wording. */
const keyOf = (word: string) => word.toLowerCase().replace(/\d{1,2}(?=[[*])/g, "").replace(/[^\p{L}\p{N}()]/gu, "");

function tokenize(text: string): Token[] {
  const clean = text.replace(WATERMARK, (found) => " ".repeat(found.length));
  const tokens: Token[] = [];
  for (const match of clean.matchAll(/[^\s—–]+[—–]*/g)) {
    const key = keyOf(match[0]);
    if (key) tokens.push({ start: match.index, end: match.index + match[0].length, key });
  }
  return tokens;
}

type Run = { kind: "same" | "changed"; a: [number, number]; b: [number, number] };

/** Runs of equal and of changed words, by longest common subsequence. Null when the texts are too long for it. */
function align(a: Token[], b: Token[]): Run[] | null {
  let head = 0;
  while (head < a.length && head < b.length && a[head].key === b[head].key) head++;
  let tail = 0;
  while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail].key === b[b.length - 1 - tail].key) tail++;
  const [rows, columns] = [a.length - head - tail, b.length - head - tail];
  if (rows * columns > MAX_CELLS) return null;

  // common[i][j]: length of the longest common subsequence of a[i:] and b[j:]
  const width = columns + 1;
  const common = new Uint16Array((rows + 1) * width);
  for (let i = rows - 1; i >= 0; i--) {
    for (let j = columns - 1; j >= 0; j--) {
      common[i * width + j] =
        a[head + i].key === b[head + j].key
          ? common[(i + 1) * width + j + 1] + 1
          : Math.max(common[(i + 1) * width + j], common[i * width + j + 1]);
    }
  }

  const runs: Run[] = [];
  const push = (kind: Run["kind"], i: number, j: number, di: number, dj: number) => {
    const last = runs[runs.length - 1];
    if (last?.kind === kind) {
      last.a[1] = i + di;
      last.b[1] = j + dj;
    } else if (di || dj) runs.push({ kind, a: [i, i + di], b: [j, j + dj] });
  };
  push("same", 0, 0, head, head);
  let i = 0;
  let j = 0;
  while (i < rows || j < columns) {
    if (i < rows && j < columns && a[head + i].key === b[head + j].key) {
      push("same", head + i++, head + j++, 1, 1);
    } else if (j >= columns || (i < rows && common[(i + 1) * width + j] >= common[i * width + j + 1])) {
      push("changed", head + i++, head + j, 1, 0);
    } else {
      push("changed", head + i, head + j++, 0, 1);
    }
  }
  push("same", a.length - tail, b.length - tail, tail, tail);
  return runs;
}

/** How well a passage can end after this word: best at the end of a sentence, worst in the middle of one. */
function pause(text: string, token: Token | undefined): number {
  if (!token) return 4;
  const last = text.slice(token.start, token.end).replace(/[”"’\])]+$/, "").slice(-1);
  return last === "." ? 4 : /[;:—–]/.test(last) ? 3 : last === "," ? 1 : 0;
}

/**
 * When a new passage ends with the words that stand before it, equal words can be matched in more than one way. This
 * moves the passage to where a reader would mark it: a whole new sub-section, not the end of one and most of the next.
 */
function settle(runs: Run[], a: Token[], b: Token[], before: string, after: string): Run[] {
  for (let index = 0; index < runs.length; index++) {
    const run = runs[index];
    if (run.kind === "same") continue;
    const added = run.a[0] === run.a[1];
    if (!added && run.b[0] !== run.b[1]) continue;
    const [tokens, text, [from, to]] = added ? [b, after, run.b] : [a, before, run.a];
    const [previous, next] = [runs[index - 1], runs[index + 1]];
    // The words beside it that it may move over; one is kept, except at the ends of the text.
    const room = (other: Run | undefined, isEnd: boolean) => (other ? other.a[1] - other.a[0] - (isEnd ? 0 : 1) : 0);
    const [left, right] = [room(previous, index === 1), room(next, index === runs.length - 2)];
    let best = { shift: 0, score: pause(text, tokens[from - 1]) + pause(text, tokens[to - 1]) };
    for (const step of [-1, 1]) {
      const limit = step < 0 ? left : right;
      for (let moved = 1; moved <= limit; moved++) {
        const [leaving, entering] = step < 0 ? [tokens[to - moved], tokens[from - moved]] : [tokens[from + moved - 1], tokens[to + moved - 1]];
        if (leaving.key !== entering.key) break;
        const score = pause(text, tokens[from + step * moved - 1]) + pause(text, tokens[to + step * moved - 1]);
        if (score > best.score) best = { shift: step * moved, score };
      }
    }
    if (!best.shift) continue;
    for (const side of ["a", "b"] as const) {
      run[side][0] += best.shift;
      run[side][1] += best.shift;
      if (previous) previous[side][1] += best.shift;
      if (next) next[side][0] += best.shift;
    }
    if (!previous) runs.unshift({ kind: "same", a: [0, best.shift], b: [0, best.shift] });
    if (!next) runs.push({ kind: "same", a: [run.a[1], a.length], b: [run.b[1], b.length] });
  }
  return runs.filter((run) => run.a[1] > run.a[0] || run.b[1] > run.b[0]);
}

const SMALL = new Set("a an and any as at be by for from has have he if in is it no not of on or shall she such that the to under who with".split(" "));

/** A lone "of the" between two rewritten passages reads as noise, so it joins them. */
function tidy(runs: Run[], a: Token[]): Run[] {
  const result: Run[] = [];
  runs.forEach((run, index) => {
    const [previous, next] = [result[result.length - 1], runs[index + 1]];
    const size = run.a[1] - run.a[0];
    const weight = (other: Run) => Math.max(other.a[1] - other.a[0], other.b[1] - other.b[0]);
    const noise =
      run.kind === "same" &&
      previous?.kind === "changed" &&
      next?.kind === "changed" &&
      size <= 3 &&
      weight(previous) + weight(next) >= size * 2 &&
      a.slice(run.a[0], run.a[1]).every((token) => SMALL.has(token.key));
    if (previous && (noise || previous.kind === run.kind)) {
      previous.a[1] = run.a[1];
      previous.b[1] = run.b[1];
    } else result.push({ kind: run.kind, a: [...run.a], b: [...run.b] });
  });
  return result;
}

/** "(1)" alone is only a new numbering of the same words. */
const isNumbering = (tokens: Token[]) => tokens.length > 0 && tokens.every((token) => /^\([0-9a-z]{1,4}\)$/.test(token.key));

export function compareTexts(before: string, after: string): Comparison | null {
  const [a, b] = [tokenize(before), tokenize(after)];
  const aligned = align(a, b);
  if (!aligned) return null;
  const result: Comparison = { before: [], after: [], ops: [], added: 0, removed: 0 };
  const say = (kind: Op["kind"], text: string, tokens: Token[]) => {
    if (tokens.length === 0) return;
    const said = text.slice(tokens[0].start, tokens[tokens.length - 1].end).replace(WATERMARK, "").replace(/\s+/g, " ");
    const last = result.ops[result.ops.length - 1];
    if (last?.kind === kind) last.text += ` ${said}`;
    else result.ops.push({ kind, text: said });
  };
  for (const run of tidy(settle(aligned, a, b, before, after), a)) {
    const [old, fresh] = [a.slice(...run.a), b.slice(...run.b)];
    if (run.kind === "same") {
      say("same", after, fresh);
      continue;
    }
    if (old.length > 0 && !isNumbering(old)) {
      result.before.push({ kind: "cut", start: old[0].start, end: old[old.length - 1].end });
      result.removed += old.length;
      say("removed", before, old);
    }
    if (fresh.length > 0) {
      const numbering = isNumbering(fresh);
      if (!numbering) {
        result.after.push({ kind: "mark", start: fresh[0].start, end: fresh[fresh.length - 1].end });
        result.added += fresh.length;
      }
      say(numbering ? "same" : "added", after, fresh);
    }
  }
  return result;
}

/** A text, or the ranges of it that take part in a comparison. */
export type Part = { text: string; scope?: readonly Range[] | null };
export type ManyComparison = Omit<Comparison, "before" | "after"> & { before: Mark[][]; after: Mark[][] };

/** Compares several sections taken together: when one section became two, words that moved to the second are not lost. */
export function compareMany(before: Part[], after: Part[]): ManyComparison | null {
  const [old, fresh] = [join(before), join(after)];
  const result = compareTexts(old.text, fresh.text);
  return result && { ...result, before: old.split(result.before), after: fresh.split(result.after) };
}

/** Joins the parts to one text, and takes marks on that text back to the parts they stand in. */
function join(parts: Part[]) {
  let text = "";
  const pieces = parts.flatMap((part, index) =>
    (part.scope ?? [{ start: 0, end: part.text.length }]).map((range) => {
      const at = text.length;
      text += `${part.text.slice(range.start, range.end)}\n`;
      return { index, at, range };
    }),
  );
  const split = (marks: Mark[]) => {
    const result: Mark[][] = parts.map(() => []);
    for (const { index, at, range } of pieces) {
      const end = at + range.end - range.start;
      for (const mark of marks) {
        if (mark.end <= at || mark.start >= end) continue;
        result[index].push({ kind: mark.kind, start: Math.max(mark.start, at) - at + range.start, end: Math.min(mark.end, end) - at + range.start });
      }
    }
    return result;
  };
  return { text, split };
}

/** How many words stand in marked places. */
export const countMarked = (text: string, marks: readonly Mark[]) => marks.reduce((sum, mark) => sum + tokenize(text.slice(mark.start, mark.end)).length, 0);

/** A sub-section or a clause in running text: a number in brackets after the end of a sentence, or after a dash. */
const NUMBERED = /\(\d{1,2}[A-Z]?\)(?=\s|$)/g;

/** Breaks a redline into lines at its sub-sections. Every word stays where it was. */
export function redlineParagraphs(parts: readonly Op[]): Op[][] {
  const lines: Op[][] = [[]];
  let before = "";
  for (const { kind, text } of parts) {
    let from = 0;
    for (const found of text.matchAll(NUMBERED)) {
      const lead = (before + text.slice(0, found.index)).trimEnd();
      if (!/[.:;\]—–]$/.test(lead)) continue;
      const piece = text.slice(from, found.index).trim();
      if (piece) lines[lines.length - 1].push({ kind, text: piece });
      if (lines[lines.length - 1].length > 0) lines.push([]);
      from = found.index;
    }
    lines[lines.length - 1].push({ kind, text: text.slice(from).trim() });
    before = (before + text).slice(-40) + " ";
  }
  return lines.filter((line) => line.length > 0);
}
