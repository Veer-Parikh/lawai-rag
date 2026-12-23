"use client";

import { ArrowUp, CalendarBlank, Stop } from "@phosphor-icons/react/dist/ssr";
import { type FormEvent, type KeyboardEvent, useEffect, useRef } from "react";
import { useHydrated } from "../auth";
import { type Scope, SCOPES, talk, useAsk, useTalk } from "../_lib/conversation";
import { isDate, longDate, today } from "../_lib/dates";
import styles from "./Composer.module.css";

const LONGEST = 2_000;
const onTouch = () => window.matchMedia("(hover: none)").matches;

/** Puts the cursor into the composer of this page, from wherever a question was offered. */
export const focusComposer = () => document.querySelector<HTMLTextAreaElement>("[data-composer]")?.focus();

type Props = {
  placeholder: string;
  /** Starts a new conversation instead of going on with the open one. */
  inNew?: boolean;
  onAsk?: () => void;
  /** The page is about asking, so the cursor starts here. Not on a phone, where the keyboard would cover the page. */
  first?: boolean;
};

export function Composer({ placeholder, inNew = false, onAsk, first = false }: Props) {
  const { draft, busy: asking } = useTalk();
  const ask = useAsk();
  const field = useRef<HTMLTextAreaElement>(null);
  const now = useHydrated() ? today() : "";
  const busy = asking && !inNew;
  const empty = !draft.question.trim();

  useEffect(() => {
    if (first && !onTouch()) field.current?.focus({ preventScroll: true });
  }, [first]);

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    if (busy) return;
    if (empty) return field.current?.focus();
    if (onTouch()) field.current?.blur(); // The keyboard would cover the answer.
    ask({}, inNew);
    onAsk?.();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    submit();
  };
  const left = LONGEST - draft.question.length;

  return (
    <form className={styles.composer} onSubmit={submit} aria-label="Ask a question">
      <div className={styles.text} data-text={draft.question || placeholder}>
        <textarea
          ref={field} data-composer rows={1} aria-label="Your question" placeholder={placeholder} maxLength={LONGEST} spellCheck
          value={draft.question} onChange={(event) => talk.edit({ question: event.target.value })} onKeyDown={onKeyDown}
        />
      </div>
      <div className={styles.row}>
        <label className={styles.pick}>
          <span className="sr-only">Where to search</span>
          <select value={draft.scope} onChange={(event) => talk.edit({ scope: event.target.value as Scope })}>
            {(Object.keys(SCOPES) as Scope[]).map((scope) => <option key={scope} value={scope}>{SCOPES[scope].label}</option>)}
          </select>
        </label>
        <label className={styles.pick} data-set={draft.asOf ? "" : undefined}>
          <CalendarBlank size={17} aria-hidden="true" />
          <span>{draft.asOf ? `Law as on ${longDate(draft.asOf)}` : "Law as on today"}</span>
          <input
            type="date" aria-label="The law as on" min="1860-01-01" max={now} value={draft.asOf ?? now}
            onClick={(event) => { try { event.currentTarget.showPicker(); } catch { /* The field itself still works. */ } }}
            onChange={({ target: { value } }) => (isDate(value) || !value) && talk.edit({ asOf: value && value < now ? value : null })}
          />
        </label>
        {left < 200 && <span className={styles.left}>{left} characters left</span>}
        {busy ? (
          <button type="button" className={styles.send} onClick={talk.stop} aria-label="Stop"><Stop size={18} weight="fill" aria-hidden="true" /></button>
        ) : (
          <button type="submit" className={styles.send} aria-disabled={empty} aria-label="Ask"><ArrowUp size={20} weight="bold" aria-hidden="true" /></button>
        )}
      </div>
    </form>
  );
}
