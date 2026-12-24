"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useMemo } from "react";
import type { ActSummary } from "../api";
import { useSession } from "../auth";
import { ACT, PAIRS, type Pair } from "../_lib/acts";
import { useAsk } from "../_lib/conversation";
import { useActs, useChanges, useCrosswalk, useMatters } from "../_lib/data";
import { longDate, shortDate } from "../_lib/dates";
import { facadeOf } from "../_lib/facade";
import { PLAIN } from "../_lib/filters";
import { listSections } from "../_lib/sections";
import { Loading, Problem } from "../_components/basics";
import { ChangeLine } from "../_components/ChangeLine";
import { Composer } from "../_components/Composer";
import { Facade, Legend } from "../_components/Facade";
import styles from "./home.module.css";

/** One for each thing that can be asked. All of them were tried against the corpus. */
export const EXAMPLES = [
  "Which BNS section replaced section 420 IPC?",
  "What changed between CrPC 154 and BNSS 173?",
  "Is section 497 IPC still in force?",
  "Woman dies within seven years of marriage after dowry demands",
  "Supreme Court on conviction based on circumstantial evidence",
] as const;

/** A code as one of the three painted pillars, with its sections as the openings of a façade. */
function Pillar({ pair, act }: { pair: Pair; act?: ActSummary }) {
  const { data } = useCrosswalk();
  const openings = useMemo(() => (data ? facadeOf(data.rows, pair.new) : []), [data, pair]);
  const { spoken, title, native } = ACT[pair.new];
  return (
    <section className={styles.pillar} data-domain={pair.domain} aria-label={title}>
      <div>
        <h2><Link href={`/codes?act=${pair.new}`}><span>{pair.subject}</span> <strong>{spoken}</strong></Link></h2>
        <p lang="hi" className={styles.native}>{native}</p>
        <p>
          Replaced the {ACT[pair.old].spoken}{act && ` on ${longDate(act.in_force_from)}`}
          {!!act?.not_in_force.length && `, except section ${listSections(act.not_in_force)}`}
        </p>
      </div>
      {openings.length > 0 && (
        <div className={styles.wall}>
          <Legend openings={openings} />
          <Facade openings={openings} name={`Sections of the ${spoken}. Arrow keys move, Enter opens.`} />
        </div>
      )}
    </section>
  );
}

function Latest() {
  const { data, error, mutate } = useChanges();
  const events = data?.events.filter((event) => event.outcome !== "unchanged").slice(0, 3);
  return (
    <section className="plane" aria-labelledby="latest-title">
      <div className="section-head"><h2 id="latest-title">Latest from the official sources</h2><Link className="link" href="/changes">All changes</Link></div>
      <Problem error={error} retry={() => mutate()} />
      {!data && !error && <Loading label="Loading the changes" />}
      {events?.length === 0 && <p className="muted">The change watch has not recorded anything yet.</p>}
      {events && events.length > 0 && <ul>{events.map((event) => <ChangeLine key={event.id} event={event} />)}</ul>}
    </section>
  );
}

function Recent() {
  const { session } = useSession();
  const { data } = useMatters();
  if (!session || !data?.length) return null;
  return (
    <section className="plane" aria-labelledby="matters-title">
      <div className="section-head"><h2 id="matters-title">Your matters</h2><Link className="link" href="/matters">All matters</Link></div>
      <ul className={styles.matters}>
        {data.slice(0, 4).map((matter) => (
          <li key={matter.id}>
            <Link href={`/matters/${matter.id}`}>{matter.title}</Link>
            <span className="muted">{matter.entry_count === 1 ? "1 saved result" : `${matter.entry_count} saved results`}, {shortDate(matter.updated_at)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function Home() {
  const router = useRouter();
  const ask = useAsk();
  const { data: acts } = useActs();
  const { data: crosswalk, error, mutate } = useCrosswalk();
  return (
    <div className="page">
      <div className={styles.door}>
        <div className={`plane ${styles.ask}`}>
          <h1 className="title">Ask India’s criminal law</h1>
          <p className="lede">Old code or new, on any date. Every answer quotes its source, and says so when there is not enough to go on.</p>
          <div className={styles.composer}><Composer first inNew placeholder="A section, a change, a case or the facts" onAsk={() => router.push("/ask")} /></div>
          <ul className={styles.examples} aria-label="Examples">
            {EXAMPLES.map((question) => (
              <li key={question}><button type="button" onClick={() => { ask({ question, ...PLAIN }, true); router.push("/ask"); }}>{question}</button></li>
            ))}
          </ul>
          <p className={styles.fine}>Research support, not legal advice. Check every authority against the official text before you rely on it.</p>
        </div>
        {error && !crosswalk ? (
          <div className={`plane ${styles.failed}`}><Problem error={error} retry={() => mutate()} /></div>
        ) : (
          PAIRS.map((pair) => <Pillar key={pair.new} pair={pair} act={acts?.find(({ code }) => code === pair.new)} />)
        )}
      </div>
      <Recent />
      <Latest />
    </div>
  );
}
