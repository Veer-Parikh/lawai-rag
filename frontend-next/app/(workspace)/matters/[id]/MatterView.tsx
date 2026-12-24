"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { deleteMatter, fetchMemo, isStatus, type Matter, type MatterEntry, updateMatter } from "../../../api";
import { refreshMatters, useMatter } from "../../../_lib/data";
import { longDate, shortDate, today } from "../../../_lib/dates";
import { say } from "../../../_lib/say";
import { BusyButton, Empty, Loading, Problem } from "../../../_components/basics";
import { Confirm, Dialog } from "../../../_components/Dialog";
import { NoteField } from "../../../_components/NoteField";
import { Gate } from "../../../_components/SignIn";
import { MatterForm, type MatterFields } from "../MatterForm";
import { savedResults } from "../Matters";
import styles from "../matters.module.css";
import { SavedResult } from "./SavedResult";

/** Takes over what was saved, and nothing else: another note may have been saved in the meantime. */
type Change = (saved: (matter: Matter) => Partial<Matter>) => Promise<unknown>;

/** True while the page is being printed: then every saved result is open. */
function usePrinting() {
  const [printing, setPrinting] = useState(false);
  useEffect(() => {
    const before = () => flushSync(() => setPrinting(true));
    const after = () => setPrinting(false);
    window.addEventListener("beforeprint", before);
    window.addEventListener("afterprint", after);
    return () => {
      window.removeEventListener("beforeprint", before);
      window.removeEventListener("afterprint", after);
    };
  }, []);
  return printing;
}

/** Named as the service names it; the browser cannot read that name from the answer. */
const memoName = (title: string) => `${title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "memo"}-memo.md`;

function DownloadMemo({ matter }: { matter: Matter }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const download = async () => {
    setBusy(true);
    setError(null);
    try {
      const url = URL.createObjectURL(new Blob([await fetchMemo(matter.id)], { type: "text/markdown;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = memoName(matter.title);
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
      say(`${link.download} was downloaded.`);
    } catch (problem) {
      setError(problem);
    }
    setBusy(false);
  };
  return (
    <>
      <BusyButton className="btn" busy={busy} onClick={download}>Download as Markdown</BusyButton>
      <Problem error={error} retry={download} />
    </>
  );
}

function Header({ matter, onChange }: { matter: Matter; onChange: Change }) {
  const router = useRouter();
  const [open, setOpen] = useState<"edit" | "delete" | null>(null);
  const close = () => setOpen(null);
  const saved = matter.entries.length;
  const edit = async (fields: MatterFields) => {
    const { title, reference } = await updateMatter(matter.id, fields);
    await onChange(() => ({ title, reference }));
    close();
  };
  const remove = async () => {
    await deleteMatter(matter.id);
    say(`“${matter.title}” was deleted.`);
    router.replace("/matters");
    void refreshMatters();
  };
  return (
    <header className={`plane ${styles.head}`}>
      <Link className="link no-print" href="/matters">All matters</Link>
      <h1>{matter.title}</h1>
      {matter.reference && <p className={styles.reference}>{matter.reference}</p>}
      <div className={`actions no-print ${styles.headActions}`}>
        <button type="button" className="btn btn-primary" disabled={saved === 0} onClick={() => window.print()}>Print or save as PDF</button>
        <DownloadMemo matter={matter} />
        <button type="button" className="link" onClick={() => setOpen("edit")}>Edit</button>
        <button type="button" className="link" onClick={() => setOpen("delete")}>Delete</button>
      </div>
      <p className="print-only">Printed from Bharat Law on {longDate(today())}. Research support, not legal advice. Check every authority against the official text.</p>
      <Dialog title="Edit the matter" open={open === "edit"} onClose={close}>
        <MatterForm start={{ title: matter.title, reference: matter.reference }} action="Save" onSave={edit} onCancel={close} />
      </Dialog>
      <Confirm title="Delete this matter?" open={open === "delete"} onClose={close} action="Delete the matter" onConfirm={remove}>
        <p>“{matter.title}”{saved === 0 ? " and its notes" : `, its notes and its ${saved === 1 ? "saved result" : `${saved} saved results`}`} will be gone for good.</p>
      </Confirm>
    </header>
  );
}

function Opened({ matter, onChange }: { matter: Matter; onChange: Change }) {
  const printing = usePrinting();
  const { entries } = matter;
  // A link from an answer names the result that was just saved.
  const [linked] = useState(() => window.location.hash.slice(1));
  // A deleted result takes the focus with it. It goes to the heading, which says how many are left.
  const heading = useRef<HTMLHeadingElement>(null);
  const count = useRef(entries.length);
  useEffect(() => {
    if (entries.length < count.current) heading.current?.focus();
    count.current = entries.length;
  }, [entries.length]);
  const saveNotes = async (text: string) => {
    const { notes } = await updateMatter(matter.id, { notes: text });
    await onChange(() => ({ notes }));
  };
  const changeEntries = (list: (entries: MatterEntry[]) => MatterEntry[]) => onChange((matter) => {
    const entries = list(matter.entries);
    return { entries, entry_count: entries.length };
  });
  return (
    <>
      <Header matter={matter} onChange={onChange} />
      <section className={`plane ${styles.notes}`} aria-label="Notes on the matter">
        <NoteField of={matter.id} label="Notes on the matter" rows={3} value={matter.notes} save={saveNotes} />
      </section>
      <section className={`plane ${styles.results}`} aria-labelledby="results-title">
        <div className="section-head">
          <h2 id="results-title" ref={heading} tabIndex={-1}>{savedResults(entries.length)}</h2>
          <p className="muted">Opened on {shortDate(matter.created_at)}</p>
        </div>
        {entries.length === 0 ? (
          <Empty title="Ask a question, then save its result here" action={<Link className="btn btn-primary" href="/ask">Ask a question</Link>}>
            Each saved result keeps its sources and their status as they are on the day you save it.
          </Empty>
        ) : (
          <ol>
            {entries.map((entry, index) => (
              <SavedResult key={entry.id} number={index + 1} entry={entry} startOpen={entry.id === linked || entries.length === 1} printing={printing} onChange={changeEntries} />
            ))}
          </ol>
        )}
      </section>
    </>
  );
}

function Loaded({ id }: { id: string }) {
  const { data, error, mutate } = useMatter(id);
  if (isStatus(error, 404)) {
    return (
      <div className="plane">
        <h1 className="title">Matter not found</h1>
        <Empty title="It is not among your matters" action={<Link className="btn btn-primary" href="/matters">See your matters</Link>}>
          It was deleted, or it was opened in another browser. Matters belong to the browser and the sign-in that opened them.
        </Empty>
      </div>
    );
  }
  if (!data) return <div className="plane">{error ? <Problem error={error} retry={() => mutate()} /> : <Loading label="Loading the matter" />}</div>;
  const change: Change = async (saved) => {
    await mutate((matter) => matter && { ...matter, ...saved(matter) }, { revalidate: false });
    void refreshMatters();
  };
  return <Opened key={data.id} matter={data} onChange={change} />;
}

export function MatterView({ id }: { id: string }) {
  return (
    <div className="page">
      <Gate need="researcher" title="Sign in to open this matter" heading="h1" className="plane">
        <Loaded id={id} />
      </Gate>
    </div>
  );
}
