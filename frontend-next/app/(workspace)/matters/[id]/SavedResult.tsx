"use client";

import { CaretDown } from "@phosphor-icons/react/dist/ssr";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";
import { deleteEntry, type Found, type MatterEntry, type SavedAnswer, updateEntryNote } from "../../../api";
import { longDate, shortDate } from "../../../_lib/dates";
import { authorities } from "../../../_lib/evidence";
import { talk, useAsk } from "../../../_lib/conversation";
import { PLAIN, scopeWords } from "../../../_lib/filters";
import { say } from "../../../_lib/say";
import { bears, type Sign, statusLabel, type Verdict, verdict } from "../../../_lib/status";
import { Tag } from "../../../_components/basics";
import { Confirm } from "../../../_components/Dialog";
import { Answer } from "../../../_components/Answer";
import { NoteField } from "../../../_components/NoteField";
import { Sources, useAuthorities } from "../../../_components/Sources";
import styles from "../matters.module.css";

const SHORT: Record<Verdict["state"], string> = {
  supported: "Supported by its sources",
  incomplete: "Supported, with points to check",
  withheld: "Answer withheld",
  abstained: "Not enough evidence",
  clarify: "One detail was missing",
  refused: "Outside what this tool covers",
};

/** The old workspace kept its verdict as a tier, and no evidence. */
const TIER: Record<SavedAnswer["confidence_tier"], [string, Sign]> = {
  HIGH: [SHORT.supported, "full"],
  MEDIUM: [SHORT.incomplete, "half"],
  LOW: [SHORT.abstained, "open"],
};

const oldName = (source: SavedAnswer["sources"][number]) => source.act_name ?? source.case_name ?? source.source_file ?? "Source without a name";

function summary({ found, confidence_tier: tier, sources }: SavedAnswer): { label: string; sign: Sign; names: string[] } {
  if (!found) {
    const [label, sign] = TIER[tier];
    return { label, sign, names: sources.map((source) => `${oldName(source)}${source.section ? `, ${/^\d/.test(source.section) ? "s. " : ""}${source.section}` : ""}`) };
  }
  const result = verdict(found);
  const said = found.answer || found.written || !bears(result);
  // Nothing rests on what was found for a question that could not be answered, so it is not named here.
  return {
    label: said ? SHORT[result.state] : "Passages, without an answer",
    sign: result.sign,
    names: bears(result) ? authorities(found).filter(({ item, used }) => item && used).map(({ label }) => label) : [],
  };
}

/** Results of the old workspace: its answer as it was written, and the names of its sources. */
function OldResult({ answer }: { answer: SavedAnswer }) {
  const plain = answer.answer.replace(/^#+\s*/gm, "").replace(/\*\*(.+?)\*\*/g, "$1");
  return (
    <div className={styles.old}>
      <p className={styles.oldText}>{plain}</p>
      {answer.citation_warnings.map((warning) => <p key={warning}><Tag sign="half">{warning}</Tag></p>)}
      {answer.sources.length > 0 && (
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Source</th><th>Section</th><th>Status when saved</th></tr></thead>
            <tbody>
              {answer.sources.map((source, index) => (
                <tr key={index}>
                  <td>{source.source_url ? <a href={source.source_url} target="_blank" rel="noreferrer">{oldName(source)}</a> : oldName(source)}</td>
                  <td>{source.section}</td>
                  <td>{statusLabel(source.legal_status).label}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** An answer as it was saved, with everything that it names open: this is what gets printed. */
function Kept({ found, asOf, scope }: { found: Found; asOf: string | null; scope: string }) {
  const list = useAuthorities(found);
  const [named, others] = [list.filter(({ used }) => used), list.filter(({ used }) => !used)];
  return (
    <>
      <Answer found={found} list={list} asOf={asOf} scope={scope} />
      {named.length > 0 && <Sources list={named} asOf={asOf} scope={scope} open="all" />}
      {others.length > 0 && (
        <details className={`${styles.others} no-print`}>
          <summary>{others.length === 1 ? "One more source was" : `${others.length} more sources were`} found and not named in the answer</summary>
          <Sources list={others} asOf={asOf} scope={scope} open="all" />
        </details>
      )}
    </>
  );
}

type Props = {
  number: number;
  entry: MatterEntry;
  startOpen: boolean;
  printing: boolean;
  onChange: (change: (entries: MatterEntry[]) => MatterEntry[]) => Promise<unknown>;
};

export function SavedResult({ number, entry, startOpen, printing, onChange }: Props) {
  const [opened, setOpened] = useState(startOpen);
  const [deleting, setDeleting] = useState(false);
  const router = useRouter();
  const ask = useAsk();
  const place = useRef<HTMLLIElement>(null);
  const { label, sign, names } = useMemo(() => summary(entry.answer), [entry.answer]);
  const open = opened || printing;
  const asked = { ...PLAIN, ...entry.answer.found?.asked };
  const limits = scopeWords(asked);
  const panel = `result-${entry.id}`;

  // The link to it was the last thing pressed, so the keyboard goes on from here too.
  useEffect(() => {
    if (window.location.hash.slice(1) !== entry.id) return;
    place.current?.scrollIntoView();
    place.current?.querySelector("button")?.focus({ preventScroll: true });
  }, [entry.id]);

  const saveNote = async (note: string) => {
    const updated = await updateEntryNote(entry.matter_id, entry.id, note);
    await onChange((entries) => entries.map((other) => (other.id === entry.id ? { ...other, note: updated.note } : other)));
  };
  const remove = async () => {
    await deleteEntry(entry.matter_id, entry.id);
    say("The result was deleted.");
    await onChange((entries) => entries.filter((other) => other.id !== entry.id));
  };
  const askAgain = () => {
    talk.begin();
    ask({ question: entry.question, ...asked, asOf: entry.as_of }, true);
    router.push("/ask");
  };

  return (
    <li ref={place} id={entry.id} className={styles.result} data-open={open || undefined}>
      <h3>
        <button type="button" className={styles.toggle} aria-expanded={open} aria-controls={open ? panel : undefined} onClick={() => setOpened(!opened)}>
          <span className={styles.number}>{number}</span>
          <span className={styles.question}>{entry.question}</span>
          {!open && <span className={styles.state}><Tag sign={sign}>{label}</Tag></span>}
          {!open && <span className={styles.saved}>{shortDate(entry.created_at)}</span>}
          <CaretDown size={18} aria-hidden="true" />
        </button>
      </h3>
      {!open && (names.length > 0 || entry.note) && (
        <div className={styles.glance}>
          {names.length > 0 && <p>{names.slice(0, 4).join(", ")}{names.length > 4 && ` and ${names.length - 4} more`}</p>}
          {entry.note && <p className={styles.firstLine}>Note: {entry.note.trim().split("\n")[0]}</p>}
        </div>
      )}
      {open && (
        <div id={panel} className={styles.panel}>
          <div className={styles.then}>
            <p>
              Saved on {longDate(entry.created_at)}{entry.as_of && `, for the law as on ${longDate(entry.as_of)}`}. Texts and statuses are as they were that day and are not updated.{limits && ` The search was limited: ${limits.replace(/^Only/, "only")}.`}
            </p>
            <div className="actions no-print">
              <button type="button" className="link" onClick={askAgain}>Ask again now</button>
              <button type="button" className="link" onClick={() => setDeleting(true)}>Delete</button>
            </div>
          </div>
          <NoteField of={entry.id} label="Your note" rows={2} value={entry.note} save={saveNote} />
          {entry.answer.found ? <Kept found={entry.answer.found} asOf={entry.as_of} scope={`r${number}`} /> : <OldResult answer={entry.answer} />}
        </div>
      )}
      <Confirm title="Delete this result?" open={deleting} onClose={() => setDeleting(false)} action="Delete the result" onConfirm={remove}>
        <p>“{entry.question}”, its sources and your note on it will be gone for good.</p>
      </Confirm>
    </li>
  );
}
