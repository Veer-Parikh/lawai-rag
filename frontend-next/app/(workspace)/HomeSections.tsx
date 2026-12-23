"use client";

import Link from "next/link";
import type { ActSummary } from "../api";
import { useSession } from "../auth";
import { ACT, PAIRS } from "../_lib/acts";
import { useActs, useChanges, useMatters } from "../_lib/data";
import { longDate, shortDate } from "../_lib/dates";
import { listSections } from "../_lib/sections";
import { Loading, Problem } from "../_components/basics";
import { ChangeLine } from "../_components/ChangeLine";
import { StackTable } from "../_components/StackTable";

const exceptions = (act: ActSummary) => (act.not_in_force.length ? `, except section ${listSections(act.not_in_force)}` : "");

function WhatReplacedWhat() {
  const { data: acts, error, mutate } = useActs();
  const act = (code: string) => acts?.find((item) => item.code === code);
  return (
    <section className="section" aria-labelledby="acts-title">
      <div className="section-head">
        <h2 id="acts-title">What replaced what</h2>
        <Link className="link" href="/crosswalk">Every section, old and new</Link>
      </div>
      <Problem error={error} retry={() => mutate()} />
      {!acts && !error && <Loading label="Loading the Acts" />}
      {acts && (
        <StackTable
          columns={["Subject", "Old law", "New law", "Brought into force by", { name: "Old sections", end: true }, { name: "New sections", end: true }]}
          rows={PAIRS.flatMap((pair) => {
            const [old, fresh] = [act(pair.old), act(pair.new)];
            if (!old || !fresh) return [];
            return [{
              key: pair.old,
              cells: [
                <Link key="subject" href={`/crosswalk?act=${pair.old}`}><strong>{pair.subject}</strong></Link>,
                <>{ACT[pair.old].title}<small>{old.repealed_on && `Repealed on ${longDate(old.repealed_on)}`}</small></>,
                <>{ACT[pair.new].title}<small>In force since {longDate(fresh.in_force_from)}{exceptions(fresh)}</small></>,
                fresh.commencement,
                old.sections_in_catalog || "No texts yet",
                fresh.sections_in_catalog || "No texts yet",
              ],
            }];
          })}
        />
      )}
    </section>
  );
}

function LatestChanges() {
  const { data, error, mutate } = useChanges();
  const events = data?.events.filter((event) => event.outcome !== "unchanged").slice(0, 3);
  return (
    <section className="section" aria-labelledby="changes-title">
      <div className="section-head">
        <h2 id="changes-title">Latest from the official sources</h2>
        <Link className="link" href="/changes">All changes</Link>
      </div>
      <Problem error={error} retry={() => mutate()} />
      {!data && !error && <Loading label="Loading the changes" />}
      {events?.length === 0 && <p className="muted">The change watch has not recorded anything yet.</p>}
      {events && events.length > 0 && <ul>{events.map((event) => <ChangeLine key={event.id} event={event} />)}</ul>}
    </section>
  );
}

function RecentMatters() {
  const { session } = useSession();
  const { data } = useMatters();
  if (!session || !data?.length) return null;
  return (
    <section className="section" aria-labelledby="matters-title">
      <div className="section-head">
        <h2 id="matters-title">Your matters</h2>
        <Link className="link" href="/matters">All matters</Link>
      </div>
      <div className="table-wrap">
        <table className="table">
          <tbody>
            {data.slice(0, 3).map((matter) => (
              <tr key={matter.id}>
                <td><Link href={`/matters/${matter.id}`}><strong>{matter.title}</strong></Link>{matter.reference && <small>{matter.reference}</small>}</td>
                <td className="num">{matter.entry_count === 1 ? "1 saved result" : `${matter.entry_count} saved results`}</td>
                <td className="end">Changed on {shortDate(matter.updated_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function HomeSections() {
  return (
    <>
      <RecentMatters />
      <WhatReplacedWhat />
      <LatestChanges />
    </>
  );
}
