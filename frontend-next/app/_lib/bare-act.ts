// Sets the running text of a section the way a bare act prints it: numbered sub-sections, clauses, provisos,
// explanations and illustrations on lines of their own. Blocks are ranges of the text as the API sent it, so no word can
// be lost, added or moved (checked in bare-act.test.ts). Display only: nothing legal is decided from the layout.

export type Range = { start: number; end: number };

export type BlockKind = "text" | "item" | "proviso" | "explanation" | "exception" | "illustrations" | "ordinal";

export type Block = Range & {
  kind: BlockKind;
  /** The marker that opens the block, "(2)" or "Explanation 1.—"; empty for plain text. */
  label: Range | null;
  /** How far the block is set in. A list inside an explanation starts again at the depth of the explanation. */
  depth: number;
};

const DASH = "—–―⎯-";
const MARKER = new RegExp(
  [
    String.raw`(?<item>\((?<name>\d{1,3}[A-Z]{0,2}|[a-z]{1,2}|[ivxl]{1,6})\))`,
    String.raw`(?<proviso>\bProvided\s+(?:further\s+|also\s+)?that\b)`,
    String.raw`(?<explanation>\bExplanation\s*(?:\d{1,2}|[IVX]{1,4})?\s*[.:]?\s*[${DASH}]+)`,
    String.raw`(?<exception>\bException\s*(?:\d{1,2}|[IVX]{1,4})?\s*[.:]?\s*[${DASH}]+)`,
    String.raw`(?<illustrations>\bIllustrations?\b(?:\s+to\s+sub-section\s+\(\d+\)|\.?(?=\s*(?:\([ai]\)|[A-Z]))))`,
    String.raw`(?<ordinal>\b(?:First|Secondly|Thirdly|Fourthly|Fifthly|Sixthly|Seventhly|Eighthly|Ninthly|Tenthly)\s*[.,]?\s*[${DASH}]+)`,
  ].join("|"),
  "g",
);

/** What may stand before a new block: the end of a sentence or clause, or a list's opening dash. */
const CLAUSE_END = new RegExp(String.raw`(?:^|[.;:\]*${DASH}]|[.;:]\s*[”"’]|[;,:]\s*(?:and|or))$`);
/** "sub-section (2)" and "clauses (a) or" point somewhere else; they open nothing. */
const REFERENCE = /\b(?:sections?|clauses?|articles?|rules?|paragraphs?|items?|under|in|of|to|by|with)\s*$/i;
/** An amendment's bracket, with its footnote number: `2[(3) Whoever`. */
const BRACKET = /\d{0,2}\s*\[\s*$/;

const STATE_LAW = /\bSTATE\s+AMENDMENTS?\b/;

/** Where India Code starts to print what some States changed for themselves (rule R8); the end of the text without that. */
export const statesFrom = (text: string): number => STATE_LAW.exec(text)?.index ?? text.length;

/**
 * The heading of whatever comes next in the Act, which text extraction leaves at the end of a section: "CHAPTER XXI OF
 * DEFAMATION", "B.—Search-warrants", "Of theft", "Admissions". The words of a section end with a stop or a bracket, so
 * a short phrase after the last one that has no stop of its own is not part of the section.
 */
const NEXT_HEADING = new RegExp(
  String.raw`(?<=[.;:\]”"’)*]\s{0,4}(?:IndiaCode\s{0,4})?)\[?(?:` +
    [
      String.raw`(?:PART|CHAPTER)\s+[IVXLC]+[A-Z]?\d?\b[\s\S]{0,260}`,
      String.raw`[A-Z]\s?\.?\s?[${DASH}]+\s?[^.;:]{3,120}`,
      String.raw`(?!IndiaCode\b)[A-Z][^.;:]{3,160}`,
    ].join("|") +
    String.raw`)$`,
);

/** Where the words of the section itself end. */
export function centralLength(text: string): number {
  const dry = (words: string) => words.replace(/\s*\bIndiaCode\s*$/, "").trimEnd();
  const own = dry(text.slice(0, statesFrom(text)));
  if (own.endsWith("…")) return own.length; // It was cut, so the next heading is not there.
  return dry(own.slice(0, NEXT_HEADING.exec(own)?.index)).length;
}

const ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx"];

type Style = "number" | "letter" | "roman";
type Level = { style: Style; last: string } | { style: "part"; kind: BlockKind; depth: number };

const letterIndex = (name: string) => (name.length === 1 ? name.charCodeAt(0) - 97 : 26 + name.charCodeAt(1) - 97);

/** Whether `name` can follow `last` in a list of this style. One may be missing: some were omitted, some not extracted. */
function follows(style: Style, last: string, name: string): boolean {
  if (style === "number") {
    const [a, b] = [last, name].map((label) => /^(\d+)([A-Z]*)$/.exec(label));
    if (!a || !b) return false;
    const step = Number(b[1]) - Number(a[1]);
    return b[2] ? step === 0 && b[2] > a[2] : step === 1 || step === 2;
  }
  if (!/^[a-z]+$/.test(name)) return false;
  const step = style === "letter" ? letterIndex(name) - letterIndex(last) : ROMAN.indexOf(name) - ROMAN.indexOf(last);
  return (style === "letter" || ROMAN.includes(name)) && (step === 1 || step === 2);
}

const opens = (name: string): Style | null => (name === "1" ? "number" : name === "a" ? "letter" : name === "i" ? "roman" : null);

export function layoutProvision(text: string, end = text.length): Block[] {
  const blocks: Block[] = [];
  const levels: Level[] = [];
  const begin = (at: number, kind: BlockKind, label: Range | null, depth: number) => {
    const last = blocks[blocks.length - 1];
    if (last) last.end = at;
    else if (text.slice(0, at).trim()) blocks.push({ kind: "text", label: null, depth: 0, start: 0, end: at });
    blocks.push({ kind, label, depth, start: at, end });
  };

  MARKER.lastIndex = 0;
  for (let match = MARKER.exec(text); match && match.index < end; match = MARKER.exec(text)) {
    const groups = match.groups ?? {};
    const lead = text.slice(Math.max(0, match.index - 80), match.index);
    const bracket = BRACKET.exec(lead)?.[0] ?? "";
    const before = lead.slice(0, lead.length - bracket.length).replace(/\s*\bIndiaCode\s*$/, "").trimEnd();
    const at = match.index - bracket.trimStart().length;
    const label = { start: match.index, end: match.index + match[0].length };
    // "(2) (i)" and "Illustrations (a)": nothing stands between the number or heading and the list that it opens.
    const previous = blocks[blocks.length - 1];
    const directly = !!previous?.label && !!groups.name && !text.slice(previous.label.end, at).trim();
    if (!directly && (REFERENCE.test(before) || !CLAUSE_END.test(before))) continue;

    if (groups.name) {
      const name = groups.name;
      let level = levels.length - 1;
      for (; level >= 0; level--) {
        const open = levels[level];
        if (open.style !== "part" && follows(open.style, open.last, name)) break;
      }
      if (level >= 0) {
        levels.length = level + 1;
        levels[level] = { style: levels[level].style as Style, last: name };
      } else {
        const style = opens(name);
        if (!style) continue;
        levels.push({ style, last: name });
      }
      // Two numbers in a row stay on one line, as they do in print; the list goes on below them.
      if (directly && previous.kind === "item") continue;
      const part = levels.findLastIndex((open) => open.style === "part");
      const outer = levels[part];
      begin(at, "item", label, levels.length - 1 - (outer?.style === "part" ? part + 1 - outer.depth : 0));
      continue;
    }

    const kind = (["proviso", "explanation", "exception", "illustrations", "ordinal"] as const).find((name) => groups[name]);
    if (!kind) continue;
    // A proviso belongs to what it follows. The other parts belong to the sub-section, so an open part ends here.
    const part = levels.findIndex((open) => open.style === "part");
    const open = levels[part];
    if (open?.style === "part" && open.kind === "illustrations" && kind === "illustrations" && match[0].includes("sub-section")) {
      begin(at, kind, label, open.depth); // "Illustrations to sub-section (3)" goes on with the letters of those before it.
      continue;
    }
    if (kind !== "proviso" && part >= 0) levels.length = part;
    const depth = levels.some((level) => level.style === "number") ? 1 : 0;
    levels.push({ style: "part", kind, depth });
    begin(at, kind, label, depth);
  }

  if (blocks.length === 0) return end > 0 ? [{ kind: "text", label: null, depth: 0, start: 0, end }] : [];
  return blocks;
}

/** Which blocks are illustrations: their heading, and the list under it until something else begins. */
export function illustrated(blocks: readonly Block[]): boolean[] {
  let depth = -1;
  return blocks.map((block) => {
    if (block.kind === "illustrations") depth = block.depth;
    else if (block.kind !== "item" || block.depth < depth) depth = -1;
    return depth >= 0;
  });
}

// ── Marks on the text ────────────────────────────────────────────────────────

/** The watermark of the India Code PDFs, which text extraction leaves between the words of the law. */
export const WATERMARK = /\s*\bIndiaCode\b/g;

export type Mark = Range & { kind: "mark" | "cut" };
export type Piece = Range & { kind: "plain" | Mark["kind"] };

/** Cuts a range into plain and marked pieces and leaves the watermark out. Marks are sorted and do not overlap. */
export function pieces(text: string, range: Range, marks: readonly Mark[]): Piece[] {
  const hidden = [...text.slice(range.start, range.end).matchAll(WATERMARK)].map((found) => ({
    start: range.start + found.index,
    end: range.start + found.index + found[0].length,
  }));
  const result: Piece[] = [];
  const add = (start: number, end: number, kind: Piece["kind"]) => {
    let from = start;
    for (const water of hidden) {
      if (water.end <= from || water.start >= end) continue;
      if (water.start > from) result.push({ start: from, end: water.start, kind });
      from = water.end;
    }
    if (from < end) result.push({ start: from, end, kind });
  };
  let at = range.start;
  for (const mark of marks) {
    const [start, end] = [Math.max(mark.start, at), Math.min(mark.end, range.end)];
    if (start >= end) continue;
    if (start > at) add(at, start, "plain");
    add(start, end, mark.kind);
    at = end;
  }
  if (at < range.end) add(at, range.end, "plain");
  return result;
}
