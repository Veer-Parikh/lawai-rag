"use client";

import Link from "next/link";
import { useState } from "react";
import type { ChangeEvent } from "../../api";
import { useSession } from "../../auth";
import { groupBy } from "../../_lib/compat";
import { useChanges } from "../../_lib/data";
import { longDate, today } from "../../_lib/dates";
import { ChangeLine, OUTCOME } from "../../_components/ChangeLine";
import { BusyButton, Empty, Loading, Problem } from "../../_components/basics";
import styles from "./changes.module.css";

const LIMIT = 200;
type Outcome = ChangeEvent["outcome"];
const OUTCOMES: Outcome[] = ["changed", "added", "new", "failed", "unchanged"];

export function Changes() {
  const { data, error, mutate, isValidating } = useChanges();
  const { session } = useSession();
  const [outcome, setOutcome] = useState<Outcome | null>(null);

  if (error && !data) return <div className={styles.space}><Problem error={error} retry={() => mutate()} /></div>;
  if (!data) return <div className={styles.space}><Loading label="Loading the changes" /></div>;

  const { events } = data;
  const sources = session?.role === "admin" ? <Link className="btn" href="/admin/sources">Check the sources now</Link> : <Link className="btn" href="/">Look up a section</Link>;
  if (events.length === 0) {
    return (
      <Empty title="Nothing has been recorded yet" action={sources}>
        The change watch writes an entry here when it checks a source for the first time, when a document changes, and when a check fails.
      </Empty>
    );
  }

  const shown = outcome ? events.filter((event) => event.outcome === outcome) : events;
  const days = groupBy(shown, (event) => today(new Date(event.checked_at)));
  return (
    <>
      <div className={styles.bar}>
        <div className="choices" role="group" aria-label="Which entries">
          <button type="button" aria-pressed={!outcome} onClick={() => setOutcome(null)}>All <span className={styles.count}>{events.length}</span></button>
          {OUTCOMES.map((kind) => {
            const count = events.filter((event) => event.outcome === kind).length;
            if (!count) return null;
            return <button key={kind} type="button" aria-pressed={outcome === kind} onClick={() => setOutcome(kind)}>{OUTCOME[kind].label} <span className={styles.count}>{count}</span></button>;
          })}
        </div>
        <BusyButton className="link" busy={isValidating} spinner={false} onClick={() => mutate()}>{isValidating ? "Loading" : "Load again"}</BusyButton>
      </div>
      <Problem error={error} retry={() => mutate()} />
      {[...days].map(([day, entries]) => (
        <section key={day} className={styles.day}>
          <h2>{longDate(day)}</h2>
          <ul>{entries.map((event) => <ChangeLine key={event.id} event={event} proof />)}</ul>
        </section>
      ))}
      {events.length >= LIMIT && <p className={styles.space}>These are the newest {LIMIT} entries. Older ones are kept by the service.</p>}
    </>
  );
}
