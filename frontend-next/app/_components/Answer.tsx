"use client";

import Link from "next/link";
import type { ReactNode } from "react";
import { ACT, domainOf } from "../_lib/acts";
import { type Authority, type Found, readable } from "../_lib/evidence";
import { plateOf } from "../_lib/plate";
import { sameSection, sectionHref } from "../_lib/sections";
import { verdict } from "../_lib/status";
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

type Props = {
  found: Found;
  list: readonly Authority[];
  /** Begins the addresses of the sources; different for each result on a page. */
  scope: string;
  /** Shows the source with this number. Without it, the numbers are plain links to the list on the page. */
  onCite?: (number: number) => void;
  /** After the verdict: what the reader can say to it. */
  children?: ReactNode;
};

/**
 * A result as it can be relied on: how far first, then what the records say or what the sources say, word for word. No
 * sentence here was written by a language model.
 */
export function Answer({ found, list, scope, onCite, children }: Props) {
  const { state, title, detail, sign } = verdict(found);
  const { answer, gate, warnings } = found;
  const relied = state === "supported" || state === "incomplete";
  const plates = platesOf(found, list);
  const quoted = answer || !relied ? [] : list.filter(({ citation, item }) => citation?.quote && item).slice(0, 4);
  const diff = answer?.diff ?? [];
  const compared = plates[0]?.ref;

  const cite = (number: number) => (
    <a
      key={number} href={`#${scope}-${number}`} className={styles.cite} aria-label={`Source ${number}`}
      onClick={onCite && ((event) => { event.preventDefault(); onCite(number); })}
    >
      {number}
    </a>
  );

  return (
    <div className={styles.answer}>
      {answer && (
        <div className={styles.said}>
          {answer.statements.map(({ text, citations }) => <p key={text}>{text} {citations.map(cite)}</p>)}
        </div>
      )}
      <div className={styles.verdict}>
        <Sign name={sign} />
        <div>
          <p><strong>{title}</strong></p>
          {gate.reasons.map((reason) => <p key={reason}>{readable(reason)}</p>)}
          {detail && <p>{detail}</p>}
        </div>
      </div>
      {warnings.map((warning) => <Note key={warning}>{readable(warning)}</Note>)}
      {children}
      {plates.length > 0 && (
        <div className={styles.plates} data-many={plates.length > 2 || undefined}>
          {plates.map(({ ref, item }) => <SectionPlate key={ref!.code + ref!.section} of={ref!} status={item!.status} />)}
        </div>
      )}
      {quoted.length > 0 && (
        <ul className={styles.quotes}>
          {quoted.map((authority) => (
            <li key={authority.number} data-domain={domainOf(authority.ref?.code)}>
              <Plate {...plateOf(authority)} />
              <div>
                <h3>{authority.title || authority.label}</h3>
                <blockquote>{clean(authority.citation!.quote)} {cite(authority.number!)}</blockquote>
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
