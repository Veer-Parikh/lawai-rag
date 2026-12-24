"use client";

import Link from "next/link";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { type CatalogResult, startCatalogBuild } from "../../api";
import { forgetTexts, useActs, useCatalogBuild, useCrosswalk, useHealth, useSources } from "../../_lib/data";
import { dateAndTime, longDate, shortDate } from "../../_lib/dates";
import { BusyButton, Loading, Note, Problem, StatusTag, Tag } from "../../_components/basics";
import { StackTable } from "../../_components/StackTable";
import type { Sign } from "../../_lib/status";
import styles from "./admin.module.css";
import { JobState } from "./JobState";

const number = (value: number) => value.toLocaleString("en-IN");

function Figure({ value, label, href }: { value: ReactNode; label: string; href?: string }) {
  return <div><dt>{href ? <Link href={href}>{label}</Link> : label}</dt><dd>{value ?? "–"}</dd></div>;
}

function Figures() {
  const { data: crosswalk } = useCrosswalk();
  const { data: acts } = useActs();
  const { data: sources } = useSources();
  const last = sources?.sources.map((source) => source.last_check?.checked_at ?? "").sort().at(-1);
  return (
    <dl className={`plane ${styles.figures}`}>
      <Figure value={crosswalk && <>{number(crosswalk.verified)} <small>of {number(crosswalk.total)}</small></>} label="Correspondences checked" href="/codes" />
      <Figure value={acts && number(acts.reduce((sum, act) => sum + act.sections_in_catalog, 0))} label="Sections with their text" />
      <Figure value={sources && <>{sources.sources.length} <small>of {sources.sources.length + sources.not_watched.length}</small></>} label="Official sources watched" href="/admin/sources" />
      <Figure value={sources && (last ? shortDate(last) : "Never")} label="Sources last checked" href="/admin/sources" />
    </dl>
  );
}

const PARTS: Record<string, { name: string; needed: string }> = {
  qdrant: { name: "Qdrant, the search index", needed: "Ask. Lookups, comparisons and dates work without it." },
  redis: { name: "Redis, the cache", needed: "Speed. Without it, a repeated question is searched again." },
  gemini: { name: "Gemini, the language model", needed: "Questions that lean on the one before. The page completes the plain ones without it." },
};
const PART_STATE: Record<string, [string, Sign]> = {
  up: ["Running", "full"], configured: ["Key is set", "full"], down: ["Cannot be reached", "crossed"], missing: ["No key", "open"],
};

function Service() {
  const { data, error, mutate } = useHealth();
  return (
    <section className="plane" aria-labelledby="service-title">
      <h2 id="service-title">Service</h2>
      <Problem error={error} retry={() => mutate()} />
      {!data && !error && <Loading label="Asking the service" />}
      {data && (
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Part</th><th>State</th><th>What depends on it</th></tr></thead>
            <tbody>
              <tr><td>The service itself</td><td><Tag sign="full">Running</Tag></td><td>Every page. Version {data.version}, settings <span className="mono">{data.config_hash}</span></td></tr>
              {Object.entries(data.dependencies).map(([key, state]) => {
                const [label, sign] = PART_STATE[state] ?? [state, "asking" as const];
                return <tr key={key}><td>{PARTS[key]?.name ?? key}</td><td><Tag sign={sign}>{label}</Tag></td><td>{PARTS[key]?.needed}</td></tr>;
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

const BUILT: Record<CatalogResult["status"], [string, Sign]> = { built: ["Read", "full"], skipped: ["Skipped", "open"], failed: ["Failed", "crossed"] };

function Texts() {
  const { data: acts, error, mutate: reload } = useActs();
  const { data, error: jobError, mutate } = useCatalogBuild();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<unknown>(null);
  const job = data?.job;
  const running = job?.status === "running";
  const results = job?.status === "completed" ? (job.result ?? []) : [];

  // The pages show the old texts until they are told that there are new ones.
  const before = useRef(running);
  useEffect(() => {
    if (before.current && !running) forgetTexts();
    before.current = running;
  }, [running]);

  const start = async () => {
    setBusy(true);
    setProblem(null);
    try {
      const started = await startCatalogBuild();
      await mutate({ job: started }, { revalidate: false });
    } catch (failure) {
      setProblem(failure);
    }
    setBusy(false);
  };

  return (
    <section className="plane" aria-labelledby="texts-title">
      <div className={styles.sectionHead}>
        <h2 id="texts-title">Texts of the Acts</h2>
        <BusyButton className="btn btn-small" busy={busy || running} onClick={start}>Read the Acts again</BusyButton>
      </div>
      <Problem error={error} retry={() => reload()} />
      <Problem error={problem ?? jobError} />
      <JobState job={job} doing="Reading the Acts" trouble={results.some(({ status }) => status !== "built")}>
        {results.length > 0 && (
          <ul className={styles.results}>
            {results.map(({ code, status, sections, reason }) => (
              <li key={code}><strong>{code}</strong> <Tag sign={BUILT[status][1]}>{BUILT[status][0]}</Tag> <span>{status === "built" ? `${number(sections)} sections` : reason}</span></li>
            ))}
          </ul>
        )}
      </JobState>
      {results.length > 0 && results.every(({ status }) => status === "skipped") && (
        <Note>
          The service did not find the PDFs of the Acts, so the texts below are unchanged. On the computer that runs it, this command reads them:
          <code className={styles.command}>python -I -m bharat_law.legal.catalog_builder</code>
        </Note>
      )}
      {!acts && !error && <Loading label="Loading the Acts" />}
      {acts && (
        <StackTable
          columns={["Act", "Status today", "In force from", "Repealed on", { name: "Sections", end: true }, "Read on"]}
          rows={acts.map((act) => ({
            key: act.code,
            cells: [
              <><strong>{act.code}</strong> <span className={styles.actTitle}>{act.title}</span></>,
              <StatusTag key="status" status={act.status} />,
              longDate(act.in_force_from),
              act.repealed_on && `${longDate(act.repealed_on)}, by ${act.repealed_by}`,
              act.sections_in_catalog ? number(act.sections_in_catalog) : <Tag sign="open">None</Tag>,
              act.catalog_built_at ? dateAndTime(act.catalog_built_at) : "Not yet",
            ],
          }))}
        />
      )}
    </section>
  );
}

export function Overview() {
  return (
    <>
      <Figures />
      <Service />
      <Texts />
    </>
  );
}
