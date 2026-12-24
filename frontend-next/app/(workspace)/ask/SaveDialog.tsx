"use client";

import Link from "next/link";
import { type FormEvent, useId, useState } from "react";
import { createMatter, type Matter, saveEntry } from "../../api";
import { useSession } from "../../auth";
import { useMatters } from "../../_lib/data";
import type { Question } from "../../_lib/filters";
import { toSavedAnswer } from "../../_lib/saved-answer";
import { forgetUnsent, hasUnsent, useUnsent } from "../../_lib/unsent";
import type { Shown } from "../../_lib/written";
import { BusyButton, Loading, Problem } from "../../_components/basics";
import { Dialog, FIRST } from "../../_components/Dialog";
import { ResearcherSignIn, SESSION_ENDED } from "../../_components/SignIn";
import styles from "./forms.module.css";

type Props = { /** Of the turn whose result is saved. */ id: string; open: boolean; onClose: () => void; asked: Question; found: Shown };

/** Where the result went, so that the matter can open with it. */
type Saved = { matter: Matter; entryId: string };

const NEW = "new";
const wordsOf = (id: string) => `save ${id}`;

function Form({ id, asked, found, onSaved, onCancel }: Omit<Props, "open" | "onClose"> & { onSaved: (saved: Saved) => void; onCancel: () => void }) {
  const { data: matters, error: loadError, mutate } = useMatters();
  const [{ chosen, title, note }, change] = useUnsent(wordsOf(id), () => ({ chosen: null as string | null, title: "", note: "" }));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [missing, setMissing] = useState(false);
  const [titleId, errorId, noteId] = [useId(), useId(), useId()];

  if (loadError && !matters) return <Problem error={loadError} retry={() => mutate()} />;
  if (!matters) return <Loading label="Loading your matters" />;
  const target = chosen ?? matters[0]?.id ?? NEW;

  const save = async (event: FormEvent) => {
    event.preventDefault();
    if (target === NEW && !title.trim()) {
      setMissing(true);
      document.getElementById(titleId)?.focus();
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const matter = matters.find((one) => one.id === target) ?? (await createMatter({ title: title.trim() }));
      // If saving fails now, the matter is there already and must not be created twice.
      if (target === NEW) {
        await mutate();
        change({ chosen: matter.id });
      }
      const entry = await saveEntry(matter.id, { question: asked.question, as_of: found.plan.as_of, answer: toSavedAnswer(found, asked), note: note.trim() });
      void mutate();
      onSaved({ matter, entryId: entry.id });
    } catch (problem) {
      setError(problem);
    } finally {
      setBusy(false);
    }
  };

  return (
    <form className={styles.form} onSubmit={save} noValidate>
      {matters.length > 0 && (
        <fieldset className={styles.options}>
          <legend>Matter</legend>
          {matters.map((matter, index) => (
            <label key={matter.id}>
              <input type="radio" name="matter" checked={target === matter.id} onChange={() => change({ chosen: matter.id })} {...(index === 0 && FIRST)} />
              <span><strong>{matter.title}</strong>{matter.reference && <small>{matter.reference}</small>}</span>
            </label>
          ))}
          <label>
            <input type="radio" name="matter" checked={target === NEW} onChange={() => change({ chosen: NEW })} />
            <span>A new matter</span>
          </label>
        </fieldset>
      )}
      {target === NEW && (
        <div className="field">
          <label htmlFor={titleId}>Title of the new matter</label>
          <input
            id={titleId} className="input" maxLength={200} value={title} placeholder="State v. Sharma"
            aria-invalid={missing} aria-describedby={missing ? errorId : undefined}
            onChange={(event) => { setMissing(false); change({ title: event.target.value }); }}
            {...(matters.length === 0 && FIRST)}
          />
          {missing && <p id={errorId} className="field-error">Give the new matter a title.</p>}
        </div>
      )}
      <div className="field">
        <label htmlFor={noteId}>Note <span className="muted">(optional)</span></label>
        <textarea id={noteId} className="input" rows={3} maxLength={5_000} value={note} onChange={(event) => change({ note: event.target.value })} />
      </div>
      <p className="field-hint">The question and its sources are stored by the service with the matter, until you delete them.</p>
      <Problem error={error} />
      <div className="actions">
        <BusyButton type="submit" className="btn btn-primary" busy={busy}>Save</BusyButton>
        <button type="button" className="btn" onClick={onCancel}>Cancel</button>
      </div>
    </form>
  );
}

export function SaveDialog({ open, onClose, ...rest }: Props) {
  const { session } = useSession();
  const [saved, setSaved] = useState<Saved | null>(null);
  const close = () => {
    forgetUnsent(wordsOf(rest.id));
    setSaved(null);
    onClose();
  };
  return (
    <Dialog title={saved ? "Saved" : "Save to a matter"} open={open} onClose={close}>
      {!session ? (
        <ResearcherSignIn>{hasUnsent(wordsOf(rest.id)) ? SESSION_ENDED : undefined}</ResearcherSignIn>
      ) : saved ? (
        <>
          <p role="status">The result is now in <strong>{saved.matter.title}</strong>, as it stands here.</p>
          <div className="actions">
            <Link className="btn btn-primary" href={`/matters/${saved.matter.id}#${saved.entryId}`} {...FIRST}>Open the matter</Link>
            <button type="button" className="btn" onClick={close}>Stay here</button>
          </div>
        </>
      ) : (
        <Form {...rest} onSaved={setSaved} onCancel={close} />
      )}
    </Dialog>
  );
}
