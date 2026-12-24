"use client";

import { CaretLeft, CaretRight } from "@phosphor-icons/react/dist/ssr";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useMemo, useState } from "react";
import type { ActSummary, CrosswalkRow, Provision } from "../../../../api";
import { useHydrated } from "../../../../auth";
import { setAddress } from "../../../../_lib/address";
import { ACT, domainOf } from "../../../../_lib/acts";
import { useAsk } from "../../../../_lib/conversation";
import { useActs, useCrosswalk, useSectionIndex } from "../../../../_lib/data";
import { isDate, today } from "../../../../_lib/dates";
import { facadeOf } from "../../../../_lib/facade";
import { PLAIN } from "../../../../_lib/filters";
import { inWords } from "../../../../_lib/follow-up";
import { codesHref, rangeText, refKey, refText, sectionHref, type SectionRef } from "../../../../_lib/sections";
import { isWithdrawn } from "../../../../_lib/status";
import { CheckedTag, Correspondence } from "../../../../_components/Correspondence";
import { Redline } from "../../../../_components/Redline";
import { ChangeSummary, explainAlone, Spread, type SpreadData, StatusLine, useSpread } from "../../../../_components/Spread";
import { History } from "./History";
import styles from "./section.module.css";

const MOST_PLATES = 4;

type PlateProps = { of: SectionRef; provision?: Provision | null; act?: ActSummary; asked: boolean; small: boolean };

/** A section with its number as large as the wall allows. The one that was asked for is the title of the page. */
function Large({ of, provision, act, asked, small }: PlateProps) {
  const known = useSectionIndex().find((entry) => refKey(entry) === refKey(of))?.heading;
  const heading = (provision?.heading ?? known ?? "").replace(/\s*\[[^\]]*\]\s*$/, "").replace(/[.—–\s]+$/, "");
  const old = provision ? isWithdrawn(provision.status) : ACT[of.code].era === "old";
  const inside = (
    <>
      <span className={styles.act}>{ACT[of.code].title}</span>
      <strong className={styles.number}><span className="sr-only">{of.code} </span>{of.section}</strong>
      <span className={styles.heading}>{heading}</span>
    </>
  );
  return (
    <div className={`${styles.large} ${old ? "boards" : ""}`} data-domain={domainOf(of.code)} data-old={old || undefined} data-small={small || undefined}>
      {asked ? <h1>{inside}</h1> : <h2><Link href={sectionHref(of)}>{inside}</Link></h2>}
      {provision && <StatusLine provision={provision} act={act} />}
    </div>
  );
}

/** The old section on the left and what became of it on the right, whichever of them was asked for. */
function Plates({ of, data }: { of: SectionRef; data: SpreadData }) {
  const { data: acts } = useActs();
  const { match, old, fresh } = data;
  const isOld = ACT[of.code].era === "old";
  const text = (ref: SectionRef) => [...old, ...fresh].find((leaf) => refKey(leaf.ref) === refKey(ref))?.provision;
  const plate = (ref: SectionRef, asked: boolean, small = false) => (
    <Large key={refText(ref)} of={ref} asked={asked} small={small} provision={text(ref)} act={acts?.find(({ code }) => code === ref.code)} />
  );
  const others = match?.sections ?? [];
  const other = ACT[ACT[of.code].other];
  const far = (
    <div className={styles.side} data-many={others.length > 1 || undefined} key="far">
      {others.slice(0, others.length > MOST_PLATES ? MOST_PLATES - 1 : MOST_PLATES).map((ref) => plate(ref, false, others.length > 1))}
      {others.length > MOST_PLATES && (
        <Link className={styles.rest} href={codesHref(of)} data-domain={domainOf(of.code)}>and {others.length - MOST_PLATES + 1} more in the {other.spoken}</Link>
      )}
      {match && others.length === 0 && (
        <div className={`${styles.none} boards`}>
          <p>{isOld ? "Not carried over" : "New"}</p>
          <span>{explainAlone(match)}</span>
          <CheckedTag row={match.rows[0] as CrosswalkRow} />
        </div>
      )}
      {!match && !data.loading && (
        <div className={`${styles.none} boards`}><p>Not in the table</p><span>What corresponds to {refText(of)} is not known here. That does not mean that it was dropped.</span></div>
      )}
    </div>
  );
  const near = <div className={styles.side} key="near">{plate(of, true)}</div>;
  return <div className={styles.plates}>{isOld ? [near, far] : [far, near]}</div>;
}

/** The sections before and after it in the same Act. */
function Neighbours({ of }: { of: SectionRef }) {
  const { data } = useCrosswalk();
  const openings = useMemo(() => (data ? facadeOf(data.rows, of.code) : []), [data, of.code]);
  const at = openings.findIndex((opening) => opening.section === of.section);
  const link = (opening: SectionRef | undefined, before: boolean) => opening && (
    <Link href={sectionHref(opening)} aria-label={`${before ? "Previous" : "Next"} section, ${refText(opening)}`}>
      {before && <CaretLeft size={16} weight="bold" aria-hidden="true" />}{opening.section}{!before && <CaretRight size={16} weight="bold" aria-hidden="true" />}
    </Link>
  );
  return at < 0 ? null : <div className={styles.neighbours}>{link(openings[at - 1], true)}{link(openings[at + 1], false)}</div>;
}

/** Both texts beside each other, or as one text with what was dropped and what was added. */
function Texts({ of, data }: { of: SectionRef; data: SpreadData }) {
  const [one, setOne] = useState(false);
  const { match, company, comparison } = data;
  const partner = match?.sections.length === 1 ? match.sections[0] : null;
  // With other sections in the same text, one redline would be full of words that nobody asked about.
  const redline = !!comparison && company.length === 0;
  const named = (refs: SectionRef[]) => refs[0] && `${ACT[refs[0].code].spoken} ${rangeText(refs, 9)}`;
  return (
    <section aria-labelledby="texts-title" className={styles.texts}>
      <h2 id="texts-title" className="sr-only">Texts</h2>
      <div className={styles.bar}>
        <ChangeSummary of={of} data={data} />
        {redline && (
          <div className="choices no-print" role="group" aria-label="How to show the difference">
            <button type="button" aria-pressed={!one} onClick={() => setOne(false)}>Side by side</button>
            <button type="button" aria-pressed={one} onClick={() => setOne(true)}>As one text</button>
          </div>
        )}
        {comparison && !redline && partner && <p className="no-print">To see everything that went into it, <Link className="link" href={sectionHref(partner)}>open {refText(partner)}</Link></p>}
      </div>
      {one && redline ? (
        <div className="plane">
          <h2 className={styles.oneTitle}>{named(data.old.map((leaf) => leaf.ref))} changed into {named(match && ACT[of.code].era === "old" ? match.refs : data.fresh.map((leaf) => leaf.ref))}</h2>
          <Redline parts={comparison.ops} />
        </div>
      ) : <Spread of={of} data={data} alone={!match || match.alone} />}
      {comparison && (
        <p className={styles.fine}>
          Only words are compared, not punctuation, case or numbering. Text that moved shows as dropped in one place and added in the other. A comparison of
          words does not say whether the effect of the law changed.
        </p>
      )}
    </section>
  );
}

function AskAbout({ of }: { of: SectionRef }) {
  const router = useRouter();
  const ask = useAsk();
  const questions = [`Supreme Court judgments on ${inWords(of)}`, `Is ${inWords(of)} in force?`];
  return (
    <section className={`${styles.ask} no-print`} aria-labelledby="ask-title">
      <h2 id="ask-title" className="heading">Ask about it</h2>
      <ul>
        {questions.map((question) => (
          <li key={question}><button type="button" className="btn" onClick={() => { ask({ question, ...PLAIN }, true); router.push("/ask"); }}>{question}</button></li>
        ))}
      </ul>
    </section>
  );
}

export function SectionView({ of }: { of: SectionRef }) {
  const ready = useHydrated();
  const asked = useSearchParams().get("on");
  const now = ready ? today() : "";
  const on = isDate(asked) && asked < now ? asked : null;
  const data = useSpread(of);
  const { match, error } = data;
  return (
    <div className="page" data-domain={domainOf(of.code)}>
      <nav className={`${styles.top} no-print`} aria-label={`Sections of the ${ACT[of.code].spoken}`}>
        <Link className="link" href={codesHref(of)}>All sections of the {ACT[of.code].spoken}</Link>
        <Neighbours of={of} />
      </nav>
      <Plates of={of} data={data} />
      {!error && match && !match.alone && (
        <section className="plane" aria-label={ACT[of.code].era === "old" ? "What replaced it" : "What it replaced"}>
          <Correspondence of={of} match={match} />
        </section>
      )}
      <Texts of={of} data={data} />
      {ready && <History of={of} on={on} now={now} onChange={(date) => setAddress({ on: date }, "replace")} />}
      <AskAbout of={of} />
    </div>
  );
}
