"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import type { Timeline as History, TimelineEvent } from "../../api";
import { useHydrated } from "../../auth";
import { setAddress, usePageTitle, useSectionInAddress } from "../../_lib/address";
import { ACT, toCode } from "../../_lib/acts";
import { useActs, useTimeline } from "../../_lib/data";
import { isDate, longDate, today } from "../../_lib/dates";
import { baseSection, counterparts, insertedLater, listSections, refText, sectionHref, type SectionRef } from "../../_lib/sections";
import { isWithdrawn, statusLabel, type Tone } from "../../_lib/status";
import { Loading, Note, Problem } from "../../_components/basics";
import { Correspondence } from "../../_components/Correspondence";
import { LawText, SectionHeading } from "../../_components/LawText";
import { SectionField } from "../../_components/SectionField";
import styles from "./timeline.module.css";

const EXAMPLES: SectionRef[] = [
  { code: "BNS", section: "106" }, { code: "IPC", section: "302" }, { code: "BNSS", section: "173" }, { code: "IEA", section: "65B" },
];

/** The day before the new laws, and their first day: the two dates that decide which law applies to an act. */
const TURN = [["2024-06-30", "Last day of the old laws"], ["2024-07-01", "First day of the new laws"]] as const;

const EVENT_TONE: Record<string, Tone> = { in_force: "ok", repealed: "bad", omitted: "bad", exception: "warn", predecessor_repealed: "bad" };

export function TimelineHeadline({ of, onChoose = () => {} }: { of: SectionRef | null; onChoose?: (ref: SectionRef) => void }) {
  return <h1 className="title">History of <SectionField value={of} onChoose={onChoose} /></h1>;
}

function AsOn({ on, now }: { on: string | null; now: string }) {
  const show = (date: string | null) => setAddress({ on: date === now ? null : date });
  return (
    <div className={styles.asOn}>
      <div className="field">
        <label htmlFor="as-on">The law as on</label>
        <input id="as-on" className="input" type="date" min="1860-01-01" max={now} value={on ?? now} onChange={(event) => isDate(event.target.value) && show(event.target.value)} />
      </div>
      <div className="choices" role="group" aria-label="Often used dates">
        <button type="button" aria-pressed={!on || on === now} onClick={() => show(null)}>Today</button>
        {TURN.map(([date, name]) => (
          <button key={date} type="button" aria-pressed={on === date} title={name} onClick={() => show(date)}>{longDate(date)}</button>
        ))}
      </div>
    </div>
  );
}

function Verdict({ history, of, on, now }: { history: History; of: SectionRef; on: string; now: string }) {
  const { data: acts } = useActs();
  const act = acts?.find((item) => item.code === history.code);
  // A section with a letter came later than its Act, and the service does not know when (see insertedLater).
  const unsure = insertedLater(of) && history.status === "in_force";
  const { label, tone } = statusLabel(history.status);
  const missing = act?.not_in_force.filter((clause) => baseSection(clause) === baseSection(of.section)) ?? [];
  const when = on === now ? `today, ${longDate(on)}` : `on ${longDate(on)}`;
  return (
    <div className={styles.verdict} aria-live="polite">
      <p className={`finding tone-${unsure ? "warn" : tone}`}>
        <strong>{label}</strong> {when}{unsure && ", if it had been inserted by then"}
      </p>
      {history.status === "partly_in_force" && missing.length > 0 && <p>{listSections(missing)} has not been brought into force.</p>}
      {insertedLater(of) && (
        <Note tone="warn">
          The letter in {refText(of)} means that an amendment put this section in after the Act was passed. The date of that amendment is not recorded here,
          so the first dates below are those of the Act and not of this section. The footnotes of the official text name the amendment.
        </Note>
      )}
    </div>
  );
}

function Rail({ events, on, now, of }: { events: TimelineEvent[]; on: string; now: string; of: SectionRef }) {
  const before = events.filter((event) => event.date <= on);
  const after = events.filter((event) => event.date > on);
  const marker = (
    <li className={styles.now} key="now"><span>{on === now ? "Today" : "As on"}</span><mark>{longDate(on)}</mark></li>
  );
  const item = (event: TimelineEvent, later: boolean) => {
    const code = toCode(event.code);
    const other = code && event.section && (code !== of.code || baseSection(event.section) !== baseSection(of.section)) ? { code, section: event.section } : null;
    return (
      <li key={`${event.date}${event.kind}${event.title}`} className={`${styles.event} tone-${EVENT_TONE[event.kind] ?? "ink"}`} data-later={later || undefined}>
        <button type="button" onClick={() => setAddress({ on: event.date })} title="Show the law as on this date">{longDate(event.date)}</button>
        <div>
          <p><strong>{event.title}</strong></p>
          {event.detail && <p>{event.detail.replace(/\b0(\d [A-Z])/g, "$1")}</p>}
          {event.instrument && !event.detail.includes(event.instrument) && <p>{event.url ? <a href={event.url} target="_blank" rel="noreferrer">{event.instrument}</a> : event.instrument}</p>}
          {other && <p><Link href={sectionHref("/timeline", other)}>History of {refText({ code: other.code, section: baseSection(other.section) })}</Link></p>}
        </div>
      </li>
    );
  };
  return <ol className={styles.rail}>{before.map((event) => item(event, false))}{marker}{after.map((event) => item(event, true))}</ol>;
}

function Text({ history, of, on, now }: { history: History; of: SectionRef; on: string; now: string }) {
  return (
    <section className={`${styles.leaf} ${isWithdrawn(history.status) ? styles.grey : ""}`} aria-label="Text of the section">
      <SectionHeading as="h2" number={baseSection(of.section)} heading={history.heading?.replace(/\s*\[[^\]]*\]\s*$/, "")} />
      {history.text ? (
        <>
          <LawText key={refText(of)} text={history.text} limit={2600} />
          <p className={styles.source}>
            {on !== now && "Only the last consolidated text is kept here, so the wording on that date may have been different. "}
            {history.act_title}{history.page_anchor && `, ${history.page_anchor} of the official PDF`}.{" "}
            <a href={history.source_url} target="_blank" rel="noreferrer">Official text</a>
          </p>
        </>
      ) : (
        <p className={styles.source}>
          The text of this section is not in the catalog. <a href={history.source_url} target="_blank" rel="noreferrer">Read it in the official text</a>
        </p>
      )}
    </section>
  );
}

function Section({ of, now }: { of: SectionRef; now: string }) {
  const asked = useSearchParams().get("on");
  const on = isDate(asked) && asked !== now ? asked : null;
  const { data, error, mutate } = useTimeline(of, on);
  const history = data && data.code === of.code && baseSection(data.section) === baseSection(of.section) ? data : null;
  const match = history ? counterparts(history.related, of) : null;

  return (
    <>
      <AsOn on={on} now={now} />
      {error ? <Problem error={error} retry={() => mutate()} /> : !history ? <Loading label="Loading the history" /> : (
        <>
          <Verdict history={history} of={of} on={on ?? now} now={now} />
          <div className={styles.columns}>
            <Rail events={history.events} on={on ?? now} now={now} of={of} />
            <Text history={history} of={of} on={on ?? now} now={now} />
          </div>
          <section className="section">
            <div className="section-head">
              <h2>{ACT[of.code].era === "old" ? "What replaced it" : "What it replaced"}</h2>
              {match && !match.alone && <Link className="link" href={sectionHref("/compare", of)}>Compare the texts</Link>}
            </div>
            <Correspondence of={of} match={match} path="/timeline" />
          </section>
        </>
      )}
    </>
  );
}

export function Timeline() {
  const [of, choose] = useSectionInAddress();
  const ready = useHydrated();
  usePageTitle(of && `History of ${refText(of)}`);
  return (
    <>
      <TimelineHeadline of={of} onChoose={choose} />
      {of && ready && <Section of={of} now={today()} />}
      {!of && (
        <>
          <p className="lede">Type a section in the headline to see when it was enacted, when it came into force, what was left out, and what replaced it.</p>
          <p className={`${styles.examples} actions`}>
            For example:
            {EXAMPLES.map((ref) => <button key={refText(ref)} type="button" className="link" onClick={() => choose(ref)}>{ACT[ref.code].spoken} {ref.section}</button>)}
          </p>
        </>
      )}
    </>
  );
}
