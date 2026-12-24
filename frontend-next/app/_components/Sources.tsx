"use client";

import { CaretDown } from "@phosphor-icons/react/dist/ssr";
import Link from "next/link";
import { useMemo, useState } from "react";
import type { Citation, Found } from "../api";
import { ACT, domainOf } from "../_lib/acts";
import { useSectionIndex } from "../_lib/data";
import { longDate, shortDate } from "../_lib/dates";
import { authorities, type Authority, readable, sourceLink, sourceName } from "../_lib/evidence";
import { judgmentHref, pointAt } from "../_lib/judgment";
import { plateOf } from "../_lib/plate";
import { excerpt, locateQuote } from "../_lib/quote";
import { refKey, sectionHref, type SectionRef } from "../_lib/sections";
import { statusLabel } from "../_lib/status";
import { StatusTag, Tag } from "./basics";
import { CopyButton } from "./CopyButton";
import { LawText } from "./LawText";
import { Plate } from "./Plate";
import styles from "./Sources.module.css";

/** Everything a result rests on, with the headings of sections that only the crosswalk knows. */
export function useAuthorities(found: Found | null): Authority[] {
  const index = useSectionIndex();
  return useMemo(() => {
    if (!found) return [];
    const headings = (ref: SectionRef) => index.find((entry) => refKey(entry) === refKey(ref))?.heading ?? "";
    return authorities(found, headings);
  }, [found, index]);
}

/** A passage of a judgment, a notification or a report: the words that matter, marked, in what stands around them. */
function Passage({ text, quote }: { text: string; quote: string }) {
  const [whole, setWhole] = useState(false);
  const marks = useMemo(() => locateQuote(text, quote), [text, quote]);
  const { start, end } = whole ? { start: 0, end: text.length } : excerpt(text, marks);
  const lead = start > 0 ? "… " : "";
  const shift = lead.length - start;
  return (
    <>
      {quote && marks.length === 0 && <blockquote className={styles.quote}>{quote}</blockquote>}
      <LawText
        as="passage"
        text={`${lead}${text.slice(start, end)}${end < text.length ? " …" : ""}`}
        marks={marks.map((mark) => ({ ...mark, start: mark.start + shift, end: mark.end + shift }))}
      />
      {end - start < text.length && <button type="button" className={`link ${styles.more}`} onClick={() => setWhole(true)}>Show the whole passage</button>}
    </>
  );
}

function Section({ text, quote }: { text: string; quote: string }) {
  const marks = useMemo(() => locateQuote(text, quote), [text, quote]);
  return (
    <>
      {quote && marks.length === 0 && <blockquote className={styles.quote}>{quote}</blockquote>}
      <LawText text={text} marks={marks} limit={1_600} />
    </>
  );
}

function Origin({ citation }: { citation: Citation }) {
  const { page, file, source, retrieved_on: retrieved } = citation;
  const link = sourceLink(citation);
  const from = `${sourceName(source)}${page ? `, page ${page}` : ""}${retrieved ? `. Our copy is from ${shortDate(retrieved)}` : ""}.`;
  if (!file) return <p>{from} {link && <a href={link} target="_blank" rel="noreferrer">{/\.pdf/i.test(link) ? "Open the official PDF" : "Open the source"}</a>}</p>;
  // A judgment is a file inside a large archive, so its link must not look like a link to the judgment.
  return (
    <>
      <p>{from}</p>
      <details>
        <summary>Where to find the judgment</summary>
        <p>It is the file <span className="mono">{file}</span> in an archive of the AWS Open Data registry.{link && <> <a href={link} rel="noreferrer">Download the archive</a>, a large file with many judgments of that year.</>}</p>
      </details>
    </>
  );
}

/** What has to be known about a source, and what can be done with it. */
function About({ authority: { item, citation, ref, kind, reference } }: { authority: Authority }) {
  const anchor = item?.anchor ?? citation?.anchor ?? "";
  const judgment = judgmentHref(anchor);
  return (
    <div className={styles.about}>
      {kind !== "statute" && reference && <p>{reference}</p>}
      {item?.relation === "successor" && item.successor_of && <p>Shown because it replaced {item.successor_of.replace(/^act:(\w+):s/, "$1 ")}.</p>}
      {item?.court_note && <Tag sign="crossed">A note in this copy says that a court struck something down. It may be this very text.</Tag>}
      {item?.notes.map((note) => <p key={note}>{readable(note)}</p>)}
      {citation && <Origin citation={citation} />}
      <div className="actions no-print">
        {judgment && <Link className="link" href={judgment} onClick={() => pointAt(anchor, citation?.quote ?? "")}>Read the judgment</Link>}
        {citation && <CopyButton text={citation.text}>Copy the citation</CopyButton>}
        {ref && <Link className="link" href={sectionHref(ref)}>{ACT[ref.code].era === "old" ? "Its history, and what replaced it" : "Its history, and what it replaced"}</Link>}
      </div>
    </div>
  );
}

export const sourceId = (scope: string, { number }: Pick<Authority, "number">, index: number) => `${scope}-${number ?? `more-${index + 1}`}`;

type Props = {
  list: readonly Authority[];
  asOf: string | null;
  /** Begins the addresses of the sources; different for each result on a page. */
  scope: string;
  /** The one that is open, or all of them. */
  open: number | "all" | null;
  onOpen?: (index: number | null) => void;
};

/** The sources in the order of their numbers, each with its words, its status and where it comes from. */
export function Sources({ list, asOf, scope, open, onOpen }: Props) {
  return (
    <ol>
      {list.map((authority, index) => {
        const { kind, item, citation, number, ref, label, title, from, used } = authority;
        const isOpen = open === "all" || open === index;
        const id = sourceId(scope, authority, index);
        const statute = kind === "statute";
        const status = item && (
          <StatusTag status={item.status}>
            {statusLabel(item.status).label}{statute && asOf && item.status !== "consolidated_text" && ` on ${longDate(asOf)}`}
          </StatusTag>
        );
        const head = (
          <>
            <Plate {...plateOf(authority)} />
            <span className={styles.name}>
              <strong>{statute ? title || label : label}</strong>
              <span>{statute ? label : from}</span>
              {status}
            </span>
            {number !== null && <span className={styles.number} data-unused={!used || undefined}><span className="sr-only">Source </span>{number}{!used && <span className="sr-only">, not named in the answer</span>}</span>}
          </>
        );
        return (
          <li key={id} id={id} className={styles.item} data-domain={domainOf(ref?.code)} data-open={isOpen || undefined}>
            <h3>
              {open === "all" ? <span className={styles.head}>{head}</span> : (
                <button type="button" className={styles.head} aria-expanded={isOpen} aria-controls={isOpen ? `${id}-text` : undefined} onClick={() => onOpen?.(isOpen ? null : index)}>
                  {head}<CaretDown size={18} aria-hidden="true" />
                </button>
              )}
            </h3>
            {isOpen && (
              <div id={`${id}-text`} className={styles.body}>
                {item && statute && <Section text={item.text} quote={citation?.quote ?? ""} />}
                {item && !statute && <Passage text={item.text} quote={citation?.quote ?? ""} />}
                {!item && citation?.quote && <blockquote className={styles.quote}>{citation.quote}</blockquote>}
                <About authority={authority} />
              </div>
            )}
          </li>
        );
      })}
    </ol>
  );
}
