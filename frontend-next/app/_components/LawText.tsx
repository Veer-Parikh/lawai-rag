"use client";

import { Fragment, type ReactNode, useMemo, useState } from "react";
import { type Block, centralLength, illustrated, layoutProvision, type Mark, pieces, type Range, statesFrom } from "../_lib/bare-act";
import styles from "./LawText.module.css";

/** The number of a footnote, before an amendment's bracket or the stars of an omission: raised, as it is in print. */
const FOOTNOTE = /(?<!\d[.,]?|\()(\d{1,2})(?=\[|\*)/;

const raised = (words: string) => words.split(FOOTNOTE).map((part, index) => (index % 2 ? <sup key={index} className={styles.footnote}>{part}</sup> : part));

function Words({ text, range, marks }: { text: string; range: Range; marks: readonly Mark[] }) {
  return pieces(text, range, marks).map((piece) => {
    const words = raised(text.slice(piece.start, piece.end));
    if (piece.kind === "mark") return <mark key={piece.start}>{words}</mark>;
    if (piece.kind === "cut") return <del key={piece.start} className={styles.cut}>{words}</del>;
    return <Fragment key={piece.start}>{words}</Fragment>;
  });
}

const CLASS: Record<Block["kind"], string> = {
  text: "", item: styles.item, proviso: "", explanation: "", exception: "", ordinal: "", illustrations: styles.illustrations,
};

function Paragraph({ text, block, marks, small, aside }: { text: string; block: Block; marks: readonly Mark[]; small: boolean; aside: boolean }) {
  const className = [styles.block, CLASS[block.kind], small ? styles.small : "", aside ? styles.aside : ""].filter(Boolean).join(" ");
  const words = (start: number, end: number): ReactNode => <Words text={text} range={{ start, end }} marks={marks} />;
  const { label, kind } = block;
  // The space after a number belongs to the number, which has a width of its own.
  const after = label ? label.end + (/^\s*/.exec(text.slice(label.end, block.end))?.[0].length ?? 0) : block.start;
  return (
    <p className={className} style={{ "--depth": block.depth } as React.CSSProperties}>
      {kind === "item" && label ? (
        <><span className={styles.number}>{words(block.start, after)}</span>{words(after, block.end)}</>
      ) : label && kind !== "proviso" ? (
        <><i>{words(block.start, label.end)}</i>{words(label.end, block.end)}</>
      ) : (
        words(block.start, block.end)
      )}
    </p>
  );
}

const overlaps = (a: Range, b: Range) => a.start < b.end && a.end > b.start;

/** Which blocks a shortened text shows: the beginning of what it is about, and every block that holds a mark. */
function shorten(blocks: Block[], marks: readonly Mark[], scope: readonly Range[] | null, limit: number): Set<number> {
  const shown = new Set<number>();
  let length = 0;
  blocks.forEach((block, index) => {
    if (scope && !scope.some((range) => overlaps(range, block))) return;
    if (length < limit || marks.some((mark) => overlaps(mark, block))) shown.add(index);
    length += block.end - block.start;
  });
  return shown;
}

type Props = {
  text: string;
  /** Sorted, and not overlapping. */
  marks?: readonly Mark[];
  /** The part that is being talked about; the rest is printed in grey. */
  scope?: readonly Range[] | null;
  /** Characters to show before "Show the whole section" is offered; marked passages are always shown. */
  limit?: number;
  /** "section" sets the numbering of an Act on lines of its own; "passage" leaves the text as it is. */
  as?: "section" | "passage";
};

/** The words of the law, exactly as the service sent them, set like a bare act. */
export function LawText({ text, marks = [], scope = null, limit = Infinity, as = "section" }: Props) {
  const [whole, setWhole] = useState(false);
  const [central, states] = as === "section" ? [centralLength(text), statesFrom(text)] : [text.length, text.length];
  const blocks = useMemo<Block[]>(
    () => (as === "section" ? layoutProvision(text, central) : [{ kind: "text", label: null, depth: 0, start: 0, end: text.length }]),
    [text, central, as],
  );
  const total = blocks.reduce((sum, block) => sum + block.end - block.start, 0);
  // A few lines more are not worth a button.
  const shown = whole || total <= limit * 1.35 ? null : shorten(blocks, marks, scope, limit);

  const small = illustrated(blocks);
  return (
    <div className={styles.law} lang="en-IN">
      {blocks.map((block, index) => {
        if (shown && !shown.has(index)) {
          const first = index === 0 || shown.has(index - 1);
          return first ? <p key={block.start} className={styles.gap}><span aria-hidden="true">…</span><span className="sr-only">Part of the text is left out here</span></p> : null;
        }
        const aside = !!scope && !scope.some((range) => overlaps(range, block));
        return <Paragraph key={block.start} text={text} block={block} marks={marks} small={small[index]} aside={aside} />;
      })}
      {shown && shown.size < blocks.length && (
        <button type="button" className={`link no-print ${styles.more}`} onClick={() => setWhole(true)}>Show the whole {as === "section" ? "section" : "passage"}</button>
      )}
      {states < text.length && (
        <details className={styles.states}>
          <summary>What some States changed for themselves</summary>
          <p>India Code prints these State amendments after the section. Bharat Law covers central law only, so they were not checked.</p>
          <p>{text.slice(states)}</p>
        </details>
      )}
    </div>
  );
}

/** "302. Punishment for murder", as a bare act opens a section. */
export function SectionHeading({ number, heading, as: Heading = "h3" }: { number: string; heading?: string | null; as?: "h2" | "h3" | "h4" }) {
  return (
    <Heading className={styles.heading}>
      <span className={styles.headingNumber}>{number}.</span> {heading?.replace(/[.—–\s]+$/, "")}
    </Heading>
  );
}
