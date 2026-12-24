"use client";

import Link from "next/link";
import type { Timeline, TimelineEvent } from "../../../../api";
import { toCode } from "../../../../_lib/acts";
import { useActs, useMender, useTimeline } from "../../../../_lib/data";
import { isDate, longDate } from "../../../../_lib/dates";
import { baseSection, insertedLater, listSections, refText, sectionHref, type SectionRef } from "../../../../_lib/sections";
import { type Sign as SignName, statusLabel } from "../../../../_lib/status";
import { Loading, Note, Problem } from "../../../../_components/basics";
import { Sign } from "../../../../_components/Sign";
import styles from "./section.module.css";

/** The day before the new laws, and their first day: the two dates that decide which law applies to an act. */
const TURN = ["2024-06-30", "2024-07-01"] as const;

const EVENT: Record<string, SignName> = { in_force: "full", repealed: "barred", omitted: "gone", exception: "dashed", predecessor_repealed: "barred" };

function Verdict({ history, of, on, now }: { history: Timeline; of: SectionRef; on: string; now: string }) {
  const { data: acts } = useActs();
  const act = acts?.find((item) => item.code === history.code);
  // A section with a letter came later than its Act, and the service does not know when (see insertedLater).
  const unsure = insertedLater(of) && history.status === "in_force";
  const { label, sign } = statusLabel(history.status);
  const missing = act?.not_in_force.filter((clause) => baseSection(clause) === baseSection(of.section)) ?? [];
  return (
    <div className={styles.verdict} aria-live="polite">
      <p className="finding">
        <Sign name={unsure ? "half" : sign} />
        <span><strong>{label}</strong> {on === now ? `today, ${longDate(on)}` : `on ${longDate(on)}`}{unsure && ", if it had been inserted by then"}</span>
      </p>
      {history.status === "partly_in_force" && missing.length > 0 && <p>{listSections(missing)} has not been brought into force.</p>}
      {on !== now && <p className="muted">Only the last consolidated text is kept here, so the wording on that date may have been different from the one above.</p>}
      {insertedLater(of) && (
        <Note>
          The letter in {refText(of)} means that an amendment put this section in after the Act was passed. The date of that amendment is not recorded here,
          so the first dates are those of the Act and not of this section. The footnotes of the official text name the amendment.
        </Note>
      )}
    </div>
  );
}

function Rail({ events, on, now, of, onChange }: { events: TimelineEvent[]; on: string; now: string; of: SectionRef; onChange: (date: string | null) => void }) {
  const mend = useMender();
  const item = (event: TimelineEvent, index: number, later: boolean) => {
    const code = toCode(event.code);
    const other = code && event.section && (code !== of.code || baseSection(event.section) !== baseSection(of.section)) ? { code, section: event.section } : null;
    return (
      <li key={`${later}${index}`} data-later={later || undefined}>
        <Sign name={EVENT[event.kind] ?? "open"} />
        <button type="button" onClick={() => onChange(event.date === now ? null : event.date)} title="Show the law as on this date">{longDate(event.date)}</button>
        <div>
          <p><strong>{event.title}</strong></p>
          {event.detail && <p>{mend(event.detail).replace(/\b0(\d [A-Z])/g, "$1")}</p>}
          {event.instrument && !event.detail.includes(event.instrument) && <p>{event.url ? <a href={event.url} target="_blank" rel="noreferrer">{event.instrument}</a> : event.instrument}</p>}
          {other && <p><Link href={sectionHref(other)}>Open {refText({ code: other.code, section: baseSection(other.section) })}</Link></p>}
        </div>
      </li>
    );
  };
  return (
    <ol className={styles.rail}>
      {events.filter((event) => event.date <= on).map((event, index) => item(event, index, false))}
      <li className={styles.now}><span>{on === now ? "Today" : "As on"}, {longDate(on)}</span></li>
      {events.filter((event) => event.date > on).map((event, index) => item(event, index, true))}
    </ol>
  );
}

/** When it was enacted, when it applied and when it ended, and what its status was on any day. */
export function History({ of, on, now, onChange }: { of: SectionRef; on: string | null; now: string; onChange: (date: string | null) => void }) {
  const { data, error, mutate } = useTimeline(of, on);
  const history = data && data.code === of.code && baseSection(data.section) === baseSection(of.section) ? data : null;
  return (
    <section className={`plane ${styles.history}`} aria-labelledby="history-title">
      <div className={styles.columns}>
        <div className={styles.verdict}>
          <h2 id="history-title" className="heading">History</h2>
          <div className={`${styles.asOn} no-print`}>
            <label htmlFor="as-on">The law as on</label>
            <input id="as-on" className="input" type="date" min="1860-01-01" max={now} value={on ?? now} onChange={({ target: { value } }) => isDate(value) && onChange(value < now ? value : null)} />
            <div className="choices" role="group" aria-label="Often used dates">
              <button type="button" aria-pressed={!on} onClick={() => onChange(null)}>Today</button>
              {TURN.map((date) => <button key={date} type="button" aria-pressed={on === date} onClick={() => onChange(date)}>{longDate(date)}</button>)}
            </div>
          </div>
          {history && <Verdict history={history} of={of} on={on ?? now} now={now} />}
        </div>
        {error ? <Problem error={error} retry={() => mutate()} /> : !history ? <Loading label="Loading the history" /> : <Rail events={history.events} on={on ?? now} now={now} of={of} onChange={onChange} />}
      </div>
    </section>
  );
}
