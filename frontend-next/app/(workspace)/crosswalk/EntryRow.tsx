"use client";

import Link from "next/link";
import { memo, useState } from "react";
import { type CrosswalkRow, verifyCrosswalkRow } from "../../api";
import { useSession } from "../../auth";
import { ACT } from "../../_lib/acts";
import { useCrosswalk } from "../../_lib/data";
import { type Entry, newSide, oldSide, rangeText, refText, sameSection, sectionHref, type SectionRef } from "../../_lib/sections";
import { BusyButton, Problem, RelationTag, Tag } from "../../_components/basics";
import { CheckedTag, rowNote } from "../../_components/Correspondence";
import { ChangeSummary, Spread, useSpread } from "../../_components/Spread";
import styles from "./crosswalk.module.css";

type Item = Entry<CrosswalkRow>;

const subject = ({ rows: [row] }: Item) => (row.to_heading ?? row.from_heading ?? "").replace(/\s*\[[^\]]*\]\s*$/, "");

/** Marks pairs as checked or not, and puts the answer of the service into the list. */
function useChecking() {
  const { mutate } = useCrosswalk();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const change = async (row: CrosswalkRow) => {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      const updated = await verifyCrosswalkRow(row.id, !row.verified);
      await mutate((data) => {
        if (!data) return data;
        const rows = data.rows.map((other) => (other.id === updated.id ? updated : other));
        return { ...data, rows, verified: rows.filter((other) => other.verified).length };
      }, { revalidate: false });
    } catch (problem) {
      setError(problem);
    }
    setBusy(false);
  };
  return { busy, error, change };
}

function Check({ row }: { row: CrosswalkRow }) {
  const { busy, error, change } = useChecking();
  return (
    <div className={styles.check}>
      <BusyButton className="btn btn-small" busy={busy} onClick={() => change(row)}>{row.verified ? "Take back the check" : "Mark as checked"}</BusyButton>
      <p className="muted">{row.verified ? "The pair then counts as not checked again." : "First compare both texts with the Gazette. Your name and the date are recorded."}</p>
      <Problem error={error} />
    </div>
  );
}

/** A group says "these became those". Whoever checks it against the Gazette can say which became which, pair by pair. */
function CheckGroup({ entry }: { entry: Item }) {
  const { busy, error, change } = useChecking();
  return (
    <div className="table-wrap">
      <table className={`table ${styles.matrix}`}>
        <caption>Tick a pair once the Gazette shows that the old section became the new one. Your name and the date are recorded.</caption>
        <thead>
          <tr><th scope="col"><span className="sr-only">Old section</span></th>{entry.fresh.map((ref) => <th key={ref.section} scope="col">{ref.section}</th>)}</tr>
        </thead>
        <tbody>
          {entry.old.map((old) => (
            <tr key={old.section}>
              <th scope="row">{refText(old)}</th>
              {entry.fresh.map((fresh) => {
                const row = entry.rows.find((item) => oldSide(item)?.section === old.section && newSide(item)?.section === fresh.section);
                return (
                  <td key={fresh.section}>
                    {row && <input type="checkbox" checked={row.verified} aria-disabled={busy || undefined} data-busy={busy || undefined} onChange={() => change(row)} aria-label={`${refText(old)} became ${refText(fresh)}`} />}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <Problem error={error} />
    </div>
  );
}

function Panel({ entry }: { entry: Item }) {
  const { session } = useSession();
  const [of, setOf] = useState<SectionRef>(entry.old[0] ?? entry.fresh[0]);
  const data = useSpread(of);
  const [row] = entry.rows;
  const note = rowNote(row);
  const partner = data.match?.sections.length === 1 ? data.match.sections[0] : null;
  return (
    <div className={styles.panel} id={`${entry.id}-panel`}>
      <div className={styles.about}>
        {note && <p>{note}</p>}
        {entry.grouped ? <p>The table lists these sections together. It does not say which became which.</p> : <div aria-live="polite"><CheckedTag row={row} /></div>}
        {session?.role === "admin" && (entry.grouped ? <CheckGroup entry={entry} /> : <Check row={row} />)}
      </div>
      {entry.old.length > 1 && (
        <div className={`${styles.pick} choices`} role="group" aria-label="Old section to compare">
          {entry.old.map((ref) => (
            <button key={ref.section} type="button" aria-pressed={sameSection(ref, of)} onClick={() => setOf(ref)}>{refText(ref)}</button>
          ))}
        </div>
      )}
      <Spread key={refText(of)} of={of} data={data} limit={700} />
      <div className={styles.panelFoot}>
        <ChangeSummary of={of} data={data} />
        <div className="actions">
          <Link className="link" href={sectionHref("/compare", of)}>Open on a page of its own</Link>
          <Link className="link" href={sectionHref("/timeline", of)}>History of {refText(of)}</Link>
          {partner && <Link className="link" href={sectionHref("/timeline", partner)}>History of {refText(partner)}</Link>}
        </div>
      </div>
    </div>
  );
}

function Checked({ rows }: { rows: CrosswalkRow[] }) {
  const done = rows.filter((row) => row.verified).length;
  if (done === 0) return <span className="muted">No</span>;
  return <Tag tone={done === rows.length ? "ok" : "warn"}>{done === rows.length ? "Yes" : `${done} of ${rows.length}`}</Tag>;
}

export const EntryRow = memo(function EntryRow({ entry, open, onToggle }: { entry: Item; open: boolean; onToggle: (id: string, open: boolean) => void }) {
  const { old, fresh, rows, grouped } = entry;
  const spoken = (refs: SectionRef[]) => refs[0] && `${ACT[refs[0].code].spoken} ${rangeText(refs)}`;
  return (
    <li id={entry.id} className={styles.entry} data-open={open || undefined}>
      <button
        type="button"
        data-row
        className={styles.row}
        aria-expanded={open}
        aria-controls={open ? `${entry.id}-panel` : undefined}
        aria-label={`${spoken(old) ?? "New"}, ${spoken(fresh) ?? "not carried over"}, ${subject(entry)}`}
        onClick={() => onToggle(entry.id, open)}
      >
        <span className={styles.section}>{old.length ? rangeText(old, 3) : ""}</span>
        <span className={styles.section}>{fresh.length ? rangeText(fresh, 3) : ""}</span>
        <span className={styles.subject}>{subject(entry)}{grouped && <small>Listed together</small>}</span>
        <span><RelationTag relation={rows[0].relation} /></span>
        <span className={styles.checked}><Checked rows={rows} /></span>
      </button>
      {open && <Panel entry={entry} />}
    </li>
  );
});
