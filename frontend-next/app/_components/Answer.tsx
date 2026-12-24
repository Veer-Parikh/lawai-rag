"use client";

import Link from "next/link";
import { Fragment, type MouseEventHandler, type ReactNode, useMemo } from "react";
import type { Found } from "../api";
import { ACT, domainOf } from "../_lib/acts";
import { useDraft } from "../_lib/conversation";
import { type Authority, readable } from "../_lib/evidence";
import { plateOf } from "../_lib/plate";
import { type Block, proseOf } from "../_lib/prose";
import { quotedIn } from "../_lib/quote";
import { sameSection, sectionHref } from "../_lib/sections";
import { bears, statusLabel, verdict } from "../_lib/status";
import { noticesOf, pointsOf } from "../_lib/written";
import { Note } from "./basics";
import styles from "./Answer.module.css";
import { Plate, SectionPlate } from "./Plate";
import { Redline } from "./Redline";
import { Sign } from "./Sign";

/** The sections that an answer from the records is about, the old law before the new one. */
function platesOf(found: Found, list: readonly Authority[]) {
  if (!found.answer) return [];
  const sections = list.filter(({ ref, item }) => ref && item).filter(({ ref }, index, all) => all.findIndex((other) => sameSection(other.ref, ref)) === index);
  return sections.sort((a, b) => Number(ACT[a.ref!.code].era === "new") - Number(ACT[b.ref!.code].era === "new")).slice(0, 4);
}

/** Without the dash that stood between the heading and the text in the printed Act. */
const clean = (quote: string) => quote.replace(/^[\s.–—-]+/, "");

/** Keeps the number of a source on the line of the word that it belongs to. */
const GLUE = "\u00a0";

/** The number of a source, which leads to it. */
export const CiteLink = ({ number, ...rest }: { number: number; href: string; onClick?: MouseEventHandler }) => <a {...rest} className={styles.cite} aria-label={`Source ${number}`}>{number}</a>;

type Cite = (number: number) => ReactNode;

/** What was written. The words that it quotes from a source are set in the letters of the law. */
export function Prose({ blocks, cite, draft = false }: { blocks: Block[]; cite: Cite; draft?: boolean }) {
  const line = (pieces: Block["items"][number]) => pieces.map((piece, index) => {
    if (typeof piece === "number") return <Fragment key={index}>{index > 0 && GLUE}{cite(piece)}</Fragment>;
    if (typeof piece === "string") return typeof pieces[index + 1] === "number" ? piece.trimEnd() : piece;
    return <span key={index} className={styles.words}>“{piece.quote}”</span>;
  });
  return (
    <div className={styles.prose} data-draft={draft || undefined}>
      {blocks.map(({ list, items }, index) => (list ? <ul key={index}>{items.map((item, at) => <li key={at}>{line(item)}</li>)}</ul> : <p key={index}>{line(items[0])}</p>))}
    </div>
  );
}

function Draft({ turn, known, cite }: { turn: string; known: readonly number[]; cite: Cite }) {
  const text = useDraft(turn);
  const blocks = useMemo(() => proseOf(text, known, null), [text, known]);
  return (
    <>
      {blocks.length > 0 && <Prose blocks={blocks} cite={cite} draft />}
      <div className={styles.writing}>
        <div className="loadbar" aria-hidden="true" />
        <p>{blocks.length > 0 ? "This is a draft. It counts when it has been checked against its sources." : "Writing an answer from the sources"}</p>
      </div>
    </>
  );
}

/** The state of the cited law, from the records, whatever was written about it. */
function Notices({ found, list, cite }: { found: Found; list: readonly Authority[]; cite: Cite }) {
  const notices = noticesOf(found);
  if (notices.length === 0) return null;
  return (
    <ul className={styles.notices}>
      {notices.map(({ number, text }) => {
        const status = list.find((authority) => number !== null && authority.number === number)?.status;
        return <li key={`${number} ${text}`}><Sign name={/\bpartly in force\b/.test(text) ? "half" : statusLabel(status).sign} /><span>{text}{number !== null && <>{GLUE}{cite(number)}</>}</span></li>;
      })}
    </ul>
  );
}

type Props = {
  found: Found;
  list: readonly Authority[];
  /** The day that was asked for, if it is not today. */
  asOf: string | null;
  /** Begins the addresses of the sources; different for each result on a page. */
  scope: string;
  /** Shows the source with this number. Without it, the numbers are plain links to the list on the page. */
  onCite?: (number: number) => void;
  /** The turn whose answer is being written now. */
  writing?: string;
  /** After the verdict: what the reader can say to it. */
  children?: ReactNode;
};

/**
 * A result as it can be relied on: what the records say, what was written from the sources, and how far both go. What a language model wrote says so.
 * Where nothing was written, the sources speak for themselves, word for word.
 */
export function Answer({ found, list, asOf, scope, onCite, writing, children }: Props) {
  const { answer, warnings, written, citations, evidence } = found;
  const known = useMemo(() => citations.map(({ number }) => number), [citations]);
  const result = verdict(found);
  const { state, title, detail, sign } = result;
  const prose = written?.state === "answered" ? written : null;
  const blocks = useMemo(() => (prose ? proseOf(prose.text, known, quotedIn(evidence.map(({ text }) => text))) : []), [prose, known, evidence]);
  const plates = platesOf(found, list);
  const quoted = answer || prose || !bears(result) ? [] : list.filter(({ citation, item }) => citation?.quote && item).slice(0, 4);
  const diff = answer?.diff ?? [];
  const compared = plates[0]?.ref;

  const cite = (number: number) => (
    <CiteLink number={number} href={`#${scope}-${number}`} onClick={onCite && ((event) => { event.preventDefault(); onCite(number); })} />
  );

  return (
    <div className={styles.answer}>
      {answer && (
        <div className={styles.said}>
          {answer.statements.map(({ text, citations: numbers }) => <p key={text}>{text}{numbers.map((number) => <Fragment key={number}>{GLUE}{cite(number)}</Fragment>)}</p>)}
        </div>
      )}
      {prose && <Prose blocks={blocks} cite={cite} />}
      {writing ? <Draft turn={writing} known={known} cite={cite} /> : (
        <>
          <Notices found={found} list={list} cite={cite} />
          <div className={styles.verdict} data-state={state}>
            <Sign name={sign} />
            <div>
              <p><strong>{title}</strong></p>
              {pointsOf(found).map((point) => <p key={point}>{readable(point)}</p>)}
              {detail && <p>{detail}</p>}
              {prose && <p className={styles.imprint}>Written by a language model from the numbered sources, and checked against them. {prose.disclaimer}</p>}
            </div>
          </div>
          {warnings.map((warning) => <Note key={warning}>{readable(warning)}</Note>)}
          {children}
        </>
      )}
      {plates.length > 0 && (
        <div className={styles.plates} data-many={plates.length > 2 || undefined}>
          {plates.map(({ ref, item }) => <SectionPlate key={ref!.code + ref!.section} of={ref!} status={item!.status} asOf={asOf} />)}
        </div>
      )}
      {!writing && quoted.length > 0 && (
        <ul className={styles.quotes}>
          {quoted.map((authority) => (
            <li key={authority.number} data-domain={domainOf(authority.ref?.code)}>
              <Plate {...plateOf(authority)} />
              <div>
                <h3>{authority.title || authority.label}</h3>
                <blockquote>{clean(authority.citation!.quote)}{GLUE}{cite(authority.number!)}</blockquote>
              </div>
            </li>
          ))}
        </ul>
      )}
      {diff.length > 0 && (
        <section className={styles.diff} data-domain={domainOf(compared?.code)} aria-label="Word by word">
          <h3>Word by word</h3>
          <Redline
            parts={diff.map(({ op, text }) => ({ kind: op, text }))}
            aside={compared && <p><Link className="link" href={sectionHref(compared)}>See both texts side by side</Link></p>}
          />
        </section>
      )}
    </div>
  );
}
