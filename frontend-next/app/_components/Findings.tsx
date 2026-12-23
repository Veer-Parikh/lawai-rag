"use client";

import Link from "next/link";
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Citation } from "../api";
import { ACT } from "../_lib/acts";
import { useSectionIndex } from "../_lib/data";
import { longDate, shortDate } from "../_lib/dates";
import { authorities, type Authority, type Found, readable, sourceLink, sourceName } from "../_lib/evidence";
import { excerpt, locateQuote } from "../_lib/quote";
import { refKey, sectionHref, type SectionRef } from "../_lib/sections";
import { isWithdrawn, statusLabel, verdict } from "../_lib/status";
import { Note, StatusTag, Tag } from "./basics";
import { LawText, SectionHeading } from "./LawText";
import styles from "./Findings.module.css";
import { Redline } from "./Redline";

/** Copies text and says so where it was asked for. */
function CopyButton({ text, children }: { text: string; children: ReactNode }) {
  const [said, setSaid] = useState("");
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setSaid("Copied");
    } catch {
      setSaid("The browser did not allow copying");
    }
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setSaid(""), 2_500);
  };
  return <button type="button" className="link" onClick={copy}><span aria-live="polite">{said || children}</span></button>;
}

/** A passage of a judgment, a notification or a report: the words that matter, marked, in what stands around them. */
function Passage({ text, quote, law }: { text: string; quote: string; law: boolean }) {
  const [whole, setWhole] = useState(false);
  const marks = useMemo(() => locateQuote(text, quote), [text, quote]);
  const { start, end } = whole ? { start: 0, end: text.length } : excerpt(text, marks);
  const lead = start > 0 ? "… " : "";
  const shift = lead.length - start;
  return (
    <div className={law ? undefined : styles.explains}>
      {quote && marks.length === 0 && <blockquote className={styles.quote}>{quote}</blockquote>}
      <LawText
        as="passage"
        text={`${lead}${text.slice(start, end)}${end < text.length ? " …" : ""}`}
        marks={marks.map((mark) => ({ ...mark, start: mark.start + shift, end: mark.end + shift }))}
      />
      {end - start < text.length && <button type="button" className={`link ${styles.more}`} onClick={() => setWhole(true)}>Show the whole passage</button>}
    </div>
  );
}

function Source({ citation }: { citation: Citation }) {
  const { page, file, source, retrieved_on: retrieved } = citation;
  const link = sourceLink(citation);
  // A judgment is a file inside the archive of a whole year, so its link must not look like a link to the judgment.
  return (
    <>
      <p>{sourceName(source)}{page && `, page ${page}`}{retrieved && <small>Our copy is from {shortDate(retrieved)}</small>}</p>
      {file ? (
        <details className={styles.file}>
          <summary>Where to find the judgment</summary>
          <p>It is the file <span className="mono">{file}</span> in a yearly archive of the AWS Open Data registry.</p>
          {link && <p><a href={link} rel="noreferrer">Download the archive</a> (all judgments of that year)</p>}
        </details>
      ) : (
        link && <p><a href={link} target="_blank" rel="noreferrer">{/\.pdf/i.test(link) ? "Open the official PDF" : "Open the source"}</a></p>
      )}
    </>
  );
}

function Margin({ authority, asOf }: { authority: Authority; asOf: string | null }) {
  const { item, citation, ref, kind, reference } = authority;
  const statute = kind === "statute";
  return (
    <aside className={styles.margin} aria-label="About this source">
      {item && (
        <StatusTag status={item.status}>
          {statusLabel(item.status).label}{statute && asOf && item.status !== "consolidated_text" && ` on ${longDate(asOf)}`}
        </StatusTag>
      )}
      {!statute && reference && <p className={styles.reference}>{reference}</p>}
      {citation && <Source citation={citation} />}
      {item?.relation === "successor" && item.successor_of && <p>Shown because it replaced {item.successor_of.replace(/^act:(\w+):s/, "$1 ")}.</p>}
      {item?.court_note && <Tag tone="bad">A note in this copy says that a court struck something down. It may be this very text.</Tag>}
      {item && item.notes.length > 0 && <ul>{item.notes.map((note) => <li key={note}>{readable(note)}</li>)}</ul>}
      <div className={`${styles.tools} no-print`}>
        {citation && <CopyButton text={citation.text}>Copy the citation</CopyButton>}
        {ref && <Link className="link" href={sectionHref("/timeline", ref)}>History</Link>}
        {ref && <Link className="link" href={sectionHref("/compare", ref)}>{ACT[ref.code].era === "old" ? "What replaced it" : "What it replaced"}</Link>}
      </div>
    </aside>
  );
}

const anchorOf = (scope: string, authority: Authority, index: number) => `${scope}-${authority.number ?? `more-${index + 1}`}`;

function Item({ authority, anchor, asOf }: { authority: Authority; anchor: string; asOf: string | null }) {
  const { kind, item, citation, number, from, section, title } = authority;
  const law = kind !== "explanatory";
  const quote = citation?.quote ?? "";
  const marks = useMemo(() => (item && kind === "statute" ? locateQuote(item.text, quote) : []), [item, kind, quote]);
  return (
    <li id={anchor} className={styles.item} tabIndex={-1}>
      <span className={styles.number}>{number}</span>
      <div className={`${styles.text} ${item && kind === "statute" && isWithdrawn(item.status) ? styles.grey : ""}`}>
        {item && from && <p className={styles.from}>{from}</p>}
        {kind === "statute" ? <SectionHeading number={section} heading={title} /> : <h3 className={law && item ? styles.case : styles.plain}>{title}</h3>}
        {item && kind === "statute" && (
          <>
            {quote && marks.length === 0 && <blockquote className={styles.quote}>{quote}</blockquote>}
            <LawText text={item.text} marks={marks} limit={1_600} />
          </>
        )}
        {item && kind !== "statute" && <Passage text={item.text} quote={quote} law={law} />}
        {!item && quote && <blockquote className={styles.quote}>{quote}</blockquote>}
      </div>
      <Margin authority={authority} asOf={asOf} />
    </li>
  );
}

function Sources({ list, asOf, scope }: { list: Authority[]; asOf: string | null; scope: string }) {
  const anchors = list.map((authority, index) => anchorOf(scope, authority, index));
  return (
    <div className={styles.sources}>
      <nav className={`${styles.index} no-print`} aria-label="Sources">
        <h2>Sources</h2>
        <ol>
          {list.map((authority, index) => (
            <li key={anchors[index]}>
              <a href={`#${anchors[index]}`}>
                <span className={styles.indexNumber}>{authority.number}</span>
                <span className={styles.indexLabel}>{authority.label}</span>
                {authority.item && <span className={`${styles.square} tone-${statusLabel(authority.item.status).tone}`} aria-hidden="true" />}
              </a>
            </li>
          ))}
        </ol>
      </nav>
      <ol className={styles.items}>
        {list.map((authority, index) => <Item key={anchors[index]} authority={authority} anchor={anchors[index]} asOf={asOf} />)}
      </ol>
    </div>
  );
}

function Statements({ answer, scope }: { answer: NonNullable<Found["answer"]>; scope: string }) {
  return (
    <div className={styles.answer}>
      {answer.statements.map(({ text, citations }) => (
        <p key={text}>
          {text}
          {citations.map((number) => <a key={number} href={`#${scope}-${number}`} className={styles.cite} aria-label={`Source ${number}`}>{number}</a>)}
        </p>
      ))}
    </div>
  );
}

type Props = {
  found: Found;
  /** The date the law was asked for, when it was not today. */
  asOf: string | null;
  /** Begins the addresses of the sources; different for each result on a page. */
  scope?: string;
  actions?: ReactNode;
  /** What the reader can do next, between the verdict and the sources. */
  children?: ReactNode;
};

/** A result as it can be relied on: the verdict first, then what the records say, then every source with its status. */
export function Findings({ found, asOf, scope = "source", actions, children }: Props) {
  const index = useSectionIndex();
  const headings = useCallback((ref: SectionRef) => index.find((entry) => refKey(entry) === refKey(ref))?.heading ?? "", [index]);
  const list = useMemo(() => authorities(found, headings), [found, headings]);
  const { state, title, detail, tone } = verdict(found);
  const { answer, gate, warnings } = found;
  const diff = answer?.diff ?? [];
  const compared = list.find(({ item, ref }) => item && ref)?.ref;

  return (
    <div className={styles.found}>
      <section className={styles.verdict} aria-label="How far this can be relied on">
        <div aria-live="polite">
          <p className={`finding tone-${tone}`}><strong>{title}</strong></p>
          {gate.reasons.map((reason) => <p key={reason} className={styles.reason}>{readable(reason)}</p>)}
          {detail && <p className={styles.reason}>{detail}</p>}
        </div>
        {actions && <div className="actions no-print">{actions}</div>}
      </section>
      {warnings.map((warning) => <Note key={warning} tone="warn">{readable(warning)}</Note>)}
      {children}
      {answer && <Statements answer={answer} scope={scope} />}
      {diff.length > 0 && (
        <section className={styles.diff} aria-label="Word by word">
          <h2>Word by word</h2>
          <Redline
            parts={diff.map(({ op, text }) => ({ kind: op, text }))}
            aside={compared && <p><Link className="link" href={sectionHref("/compare", compared)}>See both texts side by side</Link></p>}
          />
        </section>
      )}
      {list.length > 0 && (state === "abstained" ? (
        <details className={styles.set}>
          <summary>What was found, to judge for yourself <span className="muted">{list.length}</span></summary>
          <Sources list={list} asOf={asOf} scope={scope} />
        </details>
      ) : (
        <Sources list={list} asOf={asOf} scope={scope} />
      ))}
    </div>
  );
}
