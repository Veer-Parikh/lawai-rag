"use client";

import { type FormEvent, type ReactNode, useId, useState } from "react";
import { BusyButton, Problem } from "../../_components/basics";
import { FIRST } from "../../_components/Dialog";
import styles from "./matters.module.css";

export type MatterFields = { title: string; reference: string };

type Props = {
  start?: MatterFields;
  action: string;
  onSave: (fields: MatterFields) => Promise<unknown>;
  onCancel: () => void;
  children?: ReactNode;
};

export function MatterForm({ start = { title: "", reference: "" }, action, onSave, onCancel, children }: Props) {
  const [fields, setFields] = useState(start);
  const [busy, setBusy] = useState(false);
  const [missing, setMissing] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [titleId, referenceId, errorId] = [useId(), useId(), useId()];

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!fields.title.trim()) {
      setMissing(true);
      document.getElementById(titleId)?.focus();
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onSave({ title: fields.title.trim(), reference: fields.reference.trim() });
    } catch (problem) {
      setError(problem);
      setBusy(false);
    }
  };

  return (
    <form className={styles.form} onSubmit={submit} noValidate>
      <div className="field">
        <label htmlFor={titleId}>Title</label>
        <input
          id={titleId} className="input" maxLength={200} value={fields.title} placeholder="State v. Sharma" {...FIRST}
          aria-invalid={missing} aria-describedby={missing ? errorId : undefined}
          onChange={(event) => { setMissing(false); setFields({ ...fields, title: event.target.value }); }}
        />
        {missing && <p id={errorId} className="field-error">Give the matter a title.</p>}
      </div>
      <div className="field">
        <label htmlFor={referenceId}>Reference <span className="muted">(optional)</span></label>
        <input
          id={referenceId} className="input" maxLength={120} value={fields.reference} placeholder="FIR 112/2026, Saket police station"
          onChange={(event) => setFields({ ...fields, reference: event.target.value })}
        />
      </div>
      <Problem error={error} />
      <div className="actions">
        <BusyButton type="submit" className="btn btn-primary" busy={busy}>{action}</BusyButton>
        <button type="button" className="btn" onClick={onCancel}>Cancel</button>
        {children}
      </div>
    </form>
  );
}
