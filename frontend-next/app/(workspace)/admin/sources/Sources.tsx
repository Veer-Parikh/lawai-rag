"use client";

import { useEffect, useRef, useState } from "react";
import { mutate as refresh } from "swr";
import { type ChangeEvent, startSourceCheck } from "../../../api";
import { KEYS, useSources } from "../../../_lib/data";
import { dateAndTime } from "../../../_lib/dates";
import { authorityName, type Sign } from "../../../_lib/status";
import { BusyButton, Loading, Problem, Tag } from "../../../_components/basics";
import { StackTable } from "../../../_components/StackTable";
import styles from "../admin.module.css";
import { JobState } from "../JobState";

const LAST: Record<ChangeEvent["outcome"], [string, Sign]> = {
  new: ["Seen for the first time", "full"], added: ["Added", "added"], changed: ["Changed", "square"], unchanged: ["Unchanged", "open"], failed: ["Could not be read", "crossed"],
};
const COUNTED: [string, string][] = [["new", "seen for the first time"], ["changed", "changed"], ["unchanged", "unchanged"], ["failed", "could not be read"]];

function Outcome({ event }: { event: ChangeEvent | null }) {
  if (!event) return <span className="muted">Never</span>;
  const [label, sign] = LAST[event.outcome] ?? [event.outcome, "asking" as const];
  return <><Tag sign={sign}>{label}</Tag><small>{dateAndTime(event.checked_at)}</small>{event.error && <small className={styles.reason}>{event.error}</small>}</>;
}

export function Sources() {
  const { data, error, mutate } = useSources();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<unknown>(null);
  const running = data?.job?.status === "running";

  const before = useRef(running);
  useEffect(() => {
    if (before.current && !running) void refresh(KEYS.changes);
    before.current = running;
  }, [running]);

  const check = async (ids?: string[]) => {
    setBusy(true);
    setProblem(null);
    try {
      const job = await startSourceCheck(ids);
      await mutate((overview) => overview && { ...overview, job }, { revalidate: false });
    } catch (failure) {
      setProblem(failure);
    }
    setBusy(false);
  };

  if (!data) return <div className="plane">{error ? <Problem error={error} retry={() => mutate()} /> : <Loading label="Loading the sources" />}</div>;
  const { sources, not_watched: notWatched, interval_hours: hours, job } = data;
  return (
    <>
      <section className="plane" aria-labelledby="watched-title">
        <div className={styles.sectionHead}>
          <h2 id="watched-title">Watched for changes</h2>
          <BusyButton className="btn btn-small" busy={busy || running} disabled={sources.length === 0} onClick={() => check()}>Check all now</BusyButton>
        </div>
        <p className={styles.about}>
          {hours > 0 ? `The service looks at them every ${hours === 1 ? "hour" : `${hours} hours`}.` : "The service does not look by itself, only when it is asked here."} What it finds appears under Changes.
        </p>
        <Problem error={error} retry={() => mutate()} />
        <Problem error={problem} />
        <JobState job={job} doing="Checking the sources" trouble={!!job?.result?.failed}>
          {job?.result && <p>{COUNTED.filter(([key]) => job.result?.[key]).map(([key, words]) => `${job.result?.[key]} ${words}`).join(", ") || "Nothing was checked."}</p>}
        </JobState>
        <StackTable
          columns={["Source", "Last check", "Last change", { name: "Action", end: true, quiet: true }]}
          rows={sources.map((source) => ({
            key: source.source_id,
            cells: [
              <><a href={source.url} target="_blank" rel="noreferrer"><strong>{source.title}</strong></a><small>{authorityName(source.authority)}</small></>,
              <Outcome key="check" event={source.last_check} />,
              <Outcome key="change" event={source.last_change} />,
              <BusyButton key="action" className="link" busy={busy || running} spinner={false} onClick={() => check([source.source_id])}>Check now<span className="sr-only">: {source.title}</span></BusyButton>,
            ],
          }))}
        />
      </section>
      {notWatched.length > 0 && (
        <section className="plane" aria-labelledby="unwatched-title">
          <h2 id="unwatched-title">Not watched</h2>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Source</th><th>Why</th></tr></thead>
              <tbody>
                {notWatched.map((source) => <tr key={source.source_id}><td>{source.title}<small>{authorityName(source.authority)}</small></td><td>{source.reason}</td></tr>)}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
