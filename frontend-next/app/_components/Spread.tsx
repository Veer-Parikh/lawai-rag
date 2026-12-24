"use client";

import Link from "next/link";
import { Fragment, type ReactNode, useMemo, useState } from "react";
import type { ActSummary, Provision } from "../api";
import { ACT, type Code, domainOf } from "../_lib/acts";
import { centralLength, type Mark, type Range } from "../_lib/bare-act";
import { type SectionText, useActs, useCrosswalk, useProvisions } from "../_lib/data";
import { longDate } from "../_lib/dates";
import { compareMany, countMarked, type ManyComparison } from "../_lib/diff";
import { clauseRanges, type Pairing, pairingOf } from "../_lib/pairing";
import { baseSection, compareSections, type Counterparts, counterparts, listSections, rangeText, refText, sameSection, sectionHref, type SectionRef } from "../_lib/sections";
import { isWithdrawn } from "../_lib/status";
import { Loading, Problem, StatusTag } from "./basics";
import { LawText, SectionHeading } from "./LawText";
import styles from "./Spread.module.css";

/** Beyond this, the other page is a list of links: nobody reads ten sections beside one, and each text costs a request. */
const MOST_BESIDE = 9;
const MOST_TEXTS = 13;

/** A section on one of the two pages, with what differs and the part of it that the comparison is about. */
type Leaf = SectionText & { marks: Mark[]; scope: Range[] | null };

export type SpreadData = {
  match: Counterparts | null;
  /** Other sections that went into the same text, so that their words do not count as new. */
  company: SectionRef[];
  old: Leaf[];
  fresh: Leaf[];
  comparison: ManyComparison | null;
  /** Words that the new text adds, and words that are gone from the section in question. */
  added: number;
  removed: number;
  /** Both texts are there, and yet they are not compared: why. */
  notCompared: string;
  tooMany: boolean;
  loading: boolean;
  error: unknown;
  retry: () => void;
};

const central = (item: SectionText) => (item.provision ? item.provision.text.slice(0, centralLength(item.provision.text)) : "");
const leaf = (item: SectionText, marks: Mark[] = [], scope: Range[] | null = null): Leaf => ({ ...item, marks, scope });

function compose(pairing: Pairing, near: SectionText, far: SectionText[], company: SectionText[], isOld: boolean) {
  const all = [near, ...company].sort((a, b) => compareSections(a.ref.section, b.ref.section));
  const scopes = far.map((item, index) => {
    const { clauses } = pairing.others[index];
    return clauses && clauseRanges(central(item), clauses);
  });
  const plain = { near: leaf(near), far: far.map((item, index) => leaf(item, [], scopes[index])), comparison: null, added: 0, removed: 0 };
  if ([...all, ...far].some((item) => !item.provision?.text)) return { ...plain, notCompared: "" };
  if (far.some((_, index) => pairing.others[index].clauses && !scopes[index])) {
    return { ...plain, notCompared: "The sub-section that the table names could not be found in this text, so the differences are not marked." };
  }
  const nearParts = all.map((item) => ({ text: central(item) }));
  const farParts = far.map((item, index) => ({ text: central(item), scope: scopes[index] }));
  const comparison = isOld ? compareMany(nearParts, farParts) : compareMany(farParts, nearParts);
  if (!comparison) return { ...plain, notCompared: "These texts are too long to mark the differences. Read them side by side." };

  const [nearMarks, farMarks] = isOld ? [comparison.before, comparison.after] : [comparison.after, comparison.before];
  const mine = nearMarks[all.indexOf(near)];
  const [here, there] = [countMarked(central(near), mine), farMarks.reduce((sum, marks, index) => sum + countMarked(central(far[index]), marks), 0)];
  return {
    near: leaf(near, mine),
    far: far.map((item, index) => leaf(item, farMarks[index], scopes[index])),
    comparison,
    added: isOld ? there : here,
    removed: isOld ? here : there,
    notCompared: "",
  };
}

/** A section, its counterparts under the other law, all texts and the words that differ. */
export function useSpread(of: SectionRef | null): SpreadData {
  const crosswalk = useCrosswalk();
  const { match, pairing } = useMemo(() => {
    if (!crosswalk.data || !of) return { match: null, pairing: null };
    return { match: counterparts(crosswalk.data.rows, of), pairing: pairingOf(crosswalk.data.rows, of) };
  }, [crosswalk.data, of]);

  const others = pairing?.others.map(({ ref }) => ref) ?? [];
  const tooMany = others.length > MOST_BESIDE;
  const shown = useProvisions(crosswalk.data && of ? [{ code: of.code, section: baseSection(of.section) }, ...(tooMany ? [] : others)] : []);
  const wanted = pairing?.company ?? [];
  const tooManyTexts = 1 + others.length + wanted.length > MOST_TEXTS;
  const beside = useProvisions(tooMany || tooManyTexts ? [] : wanted);
  const isOld = !!of && ACT[of.code].era === "old";

  const composed = useMemo(() => {
    if (!pairing || !shown.data) return null;
    const [near, ...far] = shown.data;
    // While the answer to an earlier section is still on its way out, nothing is composed from it.
    if (!near || !sameSection(near.ref, pairing.of)) return null;
    const waiting = wanted.length > 0 && !beside.data;
    if (tooMany || far.length === 0 || waiting) {
      const notCompared = tooManyTexts && !tooMany ? "The table puts too many sections together here to mark the differences." : "";
      return { near: leaf(near), far: far.map((item) => leaf(item)), comparison: null, added: 0, removed: 0, notCompared };
    }
    return compose(pairing, near, far, beside.data ?? [], isOld);
  }, [pairing, shown.data, beside.data, wanted.length, tooMany, tooManyTexts, isOld]);

  const { near, far = [], ...rest } = composed ?? { near: null, comparison: null, added: 0, removed: 0, notCompared: "" };
  const [mine, theirs] = [near ? [near] : [], far];
  return {
    ...rest,
    match,
    company: wanted,
    old: isOld ? mine : theirs,
    fresh: isOld ? theirs : mine,
    tooMany,
    loading: (!crosswalk.data && !crosswalk.error) || (!shown.data && !shown.error) || beside.isLoading,
    error: crosswalk.data ? (shown.error ?? beside.error) : crosswalk.error,
    retry: () => {
      if (!crosswalk.data) void crosswalk.mutate();
      else void Promise.all([shown.error && shown.mutate(), beside.error && beside.mutate()]);
    },
  };
}

/** "In force since 1 July 2024, except 106(2)", from the status and the dates that the service gave. */
export function StatusLine({ provision, act }: { provision: Pick<Provision, "status" | "section" | "gone">; act?: ActSummary }) {
  const { status, section, gone } = provision;
  if (gone && status === "repealed") return <StatusTag status={status}>Repealed before the Act itself</StatusTag>;
  if (!act) return <StatusTag status={status} />;
  if (status === "repealed" && act.repealed_on) return <StatusTag status={status}>Repealed on {longDate(act.repealed_on)}</StatusTag>;
  const missing = act.not_in_force.filter((clause) => baseSection(clause) === baseSection(section));
  if (status === "in_force") return <StatusTag status={status}>In force since {longDate(act.in_force_from)}</StatusTag>;
  if (status === "partly_in_force" && missing.length) {
    return <StatusTag status={status}>In force since {longDate(act.in_force_from)}, except {listSections(missing)}</StatusTag>;
  }
  return <StatusTag status={status} />;
}

/** Sections as links, "415, 417 and 418". */
function SectionLinks({ refs }: { refs: readonly SectionRef[] }) {
  return refs.map((ref, index) => (
    <Fragment key={refText(ref)}>
      {index > 0 && (index === refs.length - 1 ? " and " : ", ")}
      <Link href={sectionHref(ref)}>{ref.section}</Link>
    </Fragment>
  ));
}

type PageProps = { era: "old" | "new"; code: Code; leaves: Leaf[]; limit?: number; children?: ReactNode };

function Page({ era, code, leaves, limit, children }: PageProps) {
  const { data: acts } = useActs();
  const first = leaves.find((item) => item.provision)?.provision;
  const grey = first ? isWithdrawn(first.status) : era === "old";
  return (
    <section className={`${styles.page} ${grey ? styles.grey : ""}`} aria-label={era === "old" ? "The old law" : "The new law"}>
      <div className={styles.pageHead}>
        <h3>{ACT[code].title}</h3>
        {first && <StatusLine provision={first} act={acts?.find((item) => item.code === code)} />}
      </div>
      {leaves.map(({ ref, provision, problem, marks, scope }) => (
        <article key={ref.section} className={styles.leaf}>
          <SectionHeading as="h4" number={ref.section} heading={provision?.heading} />
          {provision ? (
            <>
              <LawText text={provision.text} marks={marks} scope={scope} limit={limit} />
              <p className={styles.source}>
                {scope && "The grey parts came from other sections. "}
                {provision.extracted_from}{provision.page_anchor && `, ${provision.page_anchor}`}.{" "}
                <a href={provision.source_url} target="_blank" rel="noreferrer">Official text</a>
              </p>
            </>
          ) : (
            <p className={styles.missing}>{problem}</p>
          )}
        </article>
      ))}
      {children}
    </section>
  );
}

/** The old law on the left page, the new law on the right, and the words that differ marked the way a lawyer would. */
export function Spread({ of, data, limit, alone = false }: { of: SectionRef; data: SpreadData; limit?: number; /** Leave out the page that would only say that nothing is on it. */ alone?: boolean }) {
  const { match, company, old, fresh, tooMany, loading, error, retry } = data;
  const [turned, setTurned] = useState<"old" | "new" | null>(null);
  const isOld = ACT[of.code].era === "old";
  const [oldCode, newCode] = isOld ? [of.code, ACT[of.code].other] : [ACT[of.code].other, of.code];
  // On a small screen one page shows at a time, first the one that the reader did not ask for: that is the answer.
  const open = turned ?? (match && !match.alone ? (isOld ? "new" : "old") : isOld ? "old" : "new");

  if (error) return <Problem error={error} retry={retry} />;
  if (loading && old.length + fresh.length === 0) return <div className={styles.waiting}><Loading label="Loading the texts" /></div>;

  const besides = (era: "old" | "new") => {
    if ((era === "old") === isOld) {
      if (!match || company.length === 0 || tooMany) return null;
      return (
        <p className={styles.company}>
          {match.grouped ? "The table lists this section together with " : `${ACT[match.sections[0].code].spoken} ${rangeText(match.sections)} also took in `}
          {ACT[of.code].spoken} <SectionLinks refs={company} />.
          {match.grouped && " It does not say which became which."} Words that come from {company.length === 1 ? "it" : "them"} are not marked.
        </p>
      );
    }
    if (tooMany && match) {
      return (
        <div className={styles.missing}>
          <p>{refText(of)} corresponds to {match.sections.length} sections of the {ACT[match.sections[0].code].spoken}. Open one to compare it.</p>
          <ul className={styles.many}>
            {match.sections.map((ref) => <li key={ref.section}><Link href={sectionHref(ref)}>{ref.section}</Link></li>)}
          </ul>
        </div>
      );
    }
    if (match?.alone) return <p className={styles.missing}>{explainAlone(match)}</p>;
    if (!match) return <p className={styles.missing}>The table does not name {refText(of)}, so its counterpart is not known here.</p>;
    return null;
  };

  return (
    <div className={styles.spread} data-open={open} data-alone={alone || undefined} data-domain={domainOf(of.code)}>
      {!alone && <div className={`${styles.turn} choices`} role="group" aria-label="Page">
        {(["old", "new"] as const).map((era) => (
          <button key={era} type="button" aria-pressed={open === era} onClick={() => setTurned(era)}>
            {era === "old" ? `Old law, ${ACT[oldCode].spoken}` : `New law, ${ACT[newCode].spoken}`}
          </button>
        ))}
      </div>}
      {!(alone && !isOld) && <Page era="old" code={oldCode} leaves={old} limit={limit}>{besides("old")}</Page>}
      {!(alone && isOld) && <Page era="new" code={newCode} leaves={fresh} limit={limit}>{besides("new")}</Page>}
    </div>
  );
}

/** What the table says about a section without a counterpart; the first words are ours, the rest is its own note. */
export function explainAlone({ era, of, rows }: Counterparts): string {
  const notes = rows.map((row) => row.note.trim().replace(/^New Provision\s*/i, "")).filter((note) => note && !/^(?:deleted|omitted|new)\.?$/i.test(note));
  const note = [...new Set(notes)].join(" ");
  const other = ACT[ACT[of.code].other].spoken;
  const fact = `According to the table, no section of the ${other} ${era === "old" ? "carries this one on" : "corresponds to it"}.`;
  return note ? `${fact} The table notes: ${note.replace(/([^.])$/, "$1.")}` : fact;
}

/** How much the wording changed, in numbers of words. */
export function ChangeSummary({ of, data }: { of: SectionRef; data: SpreadData }) {
  const { comparison, company, notCompared, added, removed } = data;
  if (notCompared) return <p>{notCompared}</p>;
  if (!comparison) return null;
  if (!added && !removed) return <p>The wording is the same. Punctuation and numbering are not compared.</p>;
  const count = (words: number) => (words === 1 ? "1 word" : `${words.toLocaleString("en-IN")} words`);
  const dropped = <del className={styles.cut}>{count(removed)}</del>;
  const whose = company.length > 0 && ACT[of.code].era === "old" ? ` of ${refText(of)}` : "";
  if (!added) return <p>The new text drops {dropped}{whose} and adds none.</p>;
  return <p>The new text adds <mark>{count(added)}</mark>{removed > 0 && <> and drops {dropped}{whose}</>}.</p>;
}
