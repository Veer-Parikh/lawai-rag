"use client";

import { X } from "@phosphor-icons/react/dist/ssr";
import { type ReactNode, useEffect, useId, useRef, useState } from "react";
import { BusyButton, Problem } from "./basics";
import styles from "./Dialog.module.css";

/**
 * Spread on the element that a dialog starts on. `ref` serves what arrives while the dialog is open, `data-first` what is
 * there before: the browser moves the focus to the first button when it opens a dialog, so it has to be moved again.
 */
export const FIRST = { ref: (element: HTMLElement | null) => element?.focus(), "data-first": "" };

type Props = { title: string; open: boolean; onClose: () => void; children: ReactNode };

/** The browser's own dialog: it keeps the focus inside, closes on Escape and gives the focus back. */
export function Dialog({ title, open, onClose, children }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const pressedOutside = useRef(false);
  const titleId = useId();
  useEffect(() => {
    const element = dialog.current;
    if (!element || element.open === open) return;
    if (!open) return element.close();
    element.showModal();
    element.querySelector<HTMLElement>("[data-first]")?.focus();
  }, [open]);
  return (
    <dialog
      ref={dialog}
      className={styles.dialog}
      aria-labelledby={titleId}
      onClose={onClose}
      // Only a press that also began outside closes it: selecting text in a field may end there.
      onMouseDown={(event) => { pressedOutside.current = event.target === event.currentTarget; }}
      onClick={(event) => { if (pressedOutside.current && event.target === event.currentTarget) onClose(); }}
    >
      {open && (
        <div className={styles.panel}>
          <div className={styles.head}>
            <h2 id={titleId}>{title}</h2>
            <button type="button" className={styles.close} onClick={onClose} aria-label="Close"><X size={20} aria-hidden="true" /></button>
          </div>
          {children}
        </div>
      )}
    </dialog>
  );
}

/** Asks before something is deleted for good, and says what will be gone. */
export function Confirm({ action, onConfirm, children, ...dialog }: Props & { action: string; onConfirm: () => Promise<unknown> }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const confirm = async () => {
    setBusy(true);
    setError(null);
    try {
      await onConfirm();
    } catch (problem) {
      setError(problem);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Dialog {...dialog}>
      <div>{children}</div>
      <Problem error={error} />
      <div className="actions">
        <BusyButton className="btn btn-danger" busy={busy} onClick={confirm}>{action}</BusyButton>
        <button type="button" className="btn" onClick={dialog.onClose} {...FIRST}>Cancel</button>
      </div>
    </Dialog>
  );
}
