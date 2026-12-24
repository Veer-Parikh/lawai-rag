// The text of a written answer as paragraphs and lists. The numbers of its sources, and the words that it quotes from them, stand apart.

/** Words, the number of a source, or words of a source. */
export type Piece = string | number | { quote: string };
export type Block = { list: boolean; items: Piece[][] };

const TOKEN = /“[^“”]+”|"[^"]+"|\[\d{1,2}\]/g;
/** One or two words in quotation marks are a term. */
const LEAST = 3;

/** Whether a source says these words. */
export type Quoted = (words: string) => boolean;

function piecesOf(line: string, known: readonly number[], quoted: Quoted | null): Piece[] {
  // The service writes "death [1]." A number that follows the stop reads like a note, and never leaves the stop alone on a line.
  const text = line.replace(/\s*((?:\[\d{1,2}\])+)([.,;:!?]+)/g, "$2 $1");
  const pieces: Piece[] = [];
  const add = (piece: Piece) => {
    const last = pieces.at(-1);
    if (typeof piece === "string" && typeof last === "string") pieces[pieces.length - 1] = last + piece;
    else if (piece !== "") pieces.push(piece);
  };
  const words = (part: string) => part.split(/\[(\d{1,2})\]/).forEach((piece, index) => add(index % 2 === 0 ? piece : known.includes(Number(piece)) ? Number(piece) : `[${piece}]`));
  let at = 0;
  for (const { 0: token, index } of text.matchAll(TOKEN)) {
    words(text.slice(at, index));
    const inside = token.slice(1, -1).trim();
    // The service leaves quotation marks around words of the question too, and around very long ones that it has not compared.
    if (quoted && token[0] !== "[" && !/\[\d/.test(inside) && inside.split(/\s+/).length >= LEAST && quoted(inside)) add({ quote: inside });
    else words(token);
    at = index + token.length;
  }
  words(text.slice(at));
  return pieces;
}

const ITEM = /^[-•*]\s+(.+)$/;
const linesOf = (text: string) => text.split("\n").map((line) => line.trim()).filter(Boolean);

/** `quoted` is null while the text is still being written. Its end can be half of a number or of a list item then, and nobody has checked its quotations. */
export function proseOf(text: string, known: readonly number[], quoted: Quoted | null): Block[] {
  const blocks: Block[] = [];
  for (const line of linesOf(quoted ? text : text.replace(/\s*(?:\[\d{0,2}|\n\s*-)$/, ""))) {
    const item = ITEM.exec(line);
    const pieces = piecesOf(item ? item[1] : line, known, quoted);
    const last = blocks.at(-1);
    if (item && last?.list) last.items.push(pieces);
    else blocks.push({ list: !!item, items: [pieces] });
  }
  return blocks;
}

/** The same text for a memo, where only an empty line begins a new paragraph. */
export const markdown = (text: string) => linesOf(text).reduce((all, line, index, lines) => `${all}${index === 0 ? "" : ITEM.test(line) && ITEM.test(lines[index - 1]) ? "\n" : "\n\n"}${line}`, "");
