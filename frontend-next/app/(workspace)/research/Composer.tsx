"use client";

import { type FormEvent, type KeyboardEvent, useEffect, useRef } from "react";
import { useHydrated } from "../../auth";
import { isDate, longDate, today } from "../../_lib/dates";
import { research, type ResearchState, type Scope, SCOPES } from "../../_lib/research";
import styles from "./research.module.css";

const LONGEST = 2_000;
const INVITATION = "Ask about a section, a change or a case";
const onTouch = () => window.matchMedia("(hover: none)").matches;
const sizeOf = (length: number) => (length <= 64 ? "large" : length <= 170 ? "medium" : "small");

/** The question is the headline of the page: it is typed there, and it stays there above its result. */
export function Composer({ state: { form, busy, asked } }: { state: ResearchState }) {
  const field = useRef<HTMLTextAreaElement>(null);
  const now = useHydrated() ? today() : "";
  const empty = !form.question.trim();

  // A question handed over from another page is already running; an empty page waits for one.
  useEffect(() => {
    if (!research.read().asked && !onTouch()) field.current?.focus();
  }, []);

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    if (empty) return field.current?.focus();
    if (onTouch()) field.current?.blur(); // The keyboard would cover the result.
    void research.ask();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    submit();
  };

  return (
    <form className={styles.composer} onSubmit={submit} role="search" aria-label="Research">
      <h1 className="sr-only">Research</h1>
      <div className={styles.question} data-size={sizeOf(form.question.length)} data-text={form.question || INVITATION}>
        <textarea
          ref={field}
          rows={1}
          aria-label="Your question"
          placeholder={INVITATION}
          maxLength={LONGEST}
          value={form.question}
          onChange={(event) => research.edit({ question: event.target.value })}
          onKeyDown={onKeyDown}
          spellCheck
        />
      </div>
      <div className={`${styles.controls} no-print`}>
        <div className="choices" role="group" aria-label="Where to search">
          {(Object.keys(SCOPES) as Scope[]).map((scope) => (
            <button key={scope} type="button" aria-pressed={form.scope === scope} onClick={() => research.edit({ scope })}>{SCOPES[scope].label}</button>
          ))}
        </div>
        <label className={styles.asOn}>
          <span>Law as on</span>
          <input
            className="input"
            type="date"
            min="1860-01-01"
            max={now}
            value={form.asOf ?? now}
            onChange={(event) => (isDate(event.target.value) || !event.target.value) && research.edit({ asOf: event.target.value && event.target.value !== now ? event.target.value : null })}
          />
        </label>
        <div className="actions">
          {asked && !busy && <button type="button" className="link" onClick={() => { research.startOver(); field.current?.focus(); }}>New question</button>}
          {busy ? (
            <button type="button" className="btn" onClick={() => research.stop()}>Stop</button>
          ) : (
            <button type="submit" className="btn btn-primary" aria-disabled={empty}>Search</button>
          )}
        </div>
      </div>
      {form.asOf && <p className="sr-only" aria-live="polite">Statuses will be given for {longDate(form.asOf)}</p>}
    </form>
  );
}
