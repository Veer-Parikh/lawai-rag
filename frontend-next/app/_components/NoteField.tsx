"use client";

import { useId } from "react";
import { type SaveState, useAutosave } from "../_lib/autosave";
import { errorText } from "../_lib/data";
import styles from "./NoteField.module.css";

const LONGEST = 5_000;

function State({ state, length, retry }: { state: SaveState; length: number; retry: () => void }) {
  if (typeof state === "object") {
    return <span className={styles.failed} role="alert">Not saved. {errorText(state.error)} <button type="button" className="link" onClick={retry}>Save now</button></span>;
  }
  if (length > LONGEST - 300) return <span className="num">{(LONGEST - length).toLocaleString("en-IN")} characters left</span>;
  return <span className="no-print" aria-live="polite">{state === "saving" ? "Saving" : state === "saved" ? "Saved" : ""}</span>;
}

/** A note that saves itself and says so. On paper it is plain text. */
export function NoteField({ label, value, save, rows, placeholder }: { label: string; value: string; save: (text: string) => Promise<unknown>; rows: number; placeholder?: string }) {
  const { text, change, flush, state } = useAutosave(value, save);
  const id = useId();
  return (
    <div className={styles.note}>
      <div className={styles.head}>
        <label htmlFor={id}>{label}</label>
        <State state={state} length={text.length} retry={flush} />
      </div>
      <textarea id={id} className="input no-print" rows={rows} maxLength={LONGEST} placeholder={placeholder} value={text} onChange={(event) => change(event.target.value)} onBlur={flush} />
      <p className={`print-only ${styles.printed}`}>{text}</p>
    </div>
  );
}
