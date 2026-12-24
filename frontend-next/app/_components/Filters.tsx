"use client";

import { type FormEvent, type KeyboardEvent, useId, useState } from "react";
import { flushSync } from "react-dom";
import { talk, useTalk } from "../_lib/conversation";
import { today } from "../_lib/dates";
import { ACTS_COVERED, type Court, COURTS, fieldsOf, FIRST_YEAR, keepFor, type Narrow, type Scope, SCOPES, type Subject, SUBJECTS, yearProblem } from "../_lib/filters";
import { parseSection, refText, type SectionRef } from "../_lib/sections";
import { SectionOptions, useSectionCombobox } from "./combobox";
import { Dialog } from "./Dialog";
import styles from "./Filters.module.css";

const thisYear = () => Number(today().slice(0, 4));
const number = (year: string) => (year ? Number(year) : undefined);

/** One of the six codes and a section of it, by number or by words from its heading. */
function CitedSection({ text, onText, onChoose, problem }: { text: string; onText: (text: string) => void; onChoose: (ref: SectionRef) => void; problem: string }) {
  const [id, hint] = [useId(), useId()];
  const box = useSectionCombobox({ limit: 5, onChoose: ({ code, section }) => onChoose({ code, section }) });
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (box.options.length === 0) return; // Enter uses the filters, Escape leaves them
    if (event.key !== "Escape") return box.input.onKeyDown(event);
    event.preventDefault(); // closes the suggestions, not the dialog with everything that was set in it
    box.close();
  };
  return (
    <div className="field">
      <label htmlFor={id}>That cite the section <span className="muted">(optional)</span></label>
      <input
        id={id} className="input" {...box.input} onKeyDown={onKeyDown} placeholder="IPC 302, 65B, dowry death" value={text}
        aria-invalid={!!problem} aria-describedby={hint} onBlur={box.close}
        onChange={(event) => { onText(event.target.value); box.edit(event.target.value); }}
      />
      <SectionOptions box={box} className={styles.options} />
      <p id={hint} className={problem ? "field-error" : "field-hint"}>{problem || "A judgment counts if this section is named near the passage that was found."}</p>
    </div>
  );
}

function Form({ onClose }: { onClose: () => void }) {
  const { draft } = useTalk();
  const [scope, setScope] = useState<Scope>(draft.scope);
  const [narrow, setNarrow] = useState<Narrow>(draft.narrow);
  const [from, setFrom] = useState(`${draft.narrow.from ?? ""}`);
  const [to, setTo] = useState(`${draft.narrow.to ?? ""}`);
  const [cites, setCites] = useState(draft.narrow.cites ? refText(draft.narrow.cites) : "");
  const [checked, setChecked] = useState(false);
  const [group, yearsHint, subjectId] = [useId(), useId(), useId()];

  const fields = fieldsOf(scope);
  const wrongYears = fields.includes("from") && checked ? yearProblem(from, to, thisYear()) : "";
  const { code, section } = parseSection(cites);
  const cited = code && section ? { code, section } : undefined;
  const wrongSection = fields.includes("cites") && checked && cites.trim() && !cited ? "Name the section with its Act, such as IPC 302." : "";
  const change = (patch: Narrow) => setNarrow({ ...narrow, ...patch });
  const acts = narrow.acts ?? [];

  const use = (event: FormEvent) => {
    event.preventDefault();
    if (fields.includes("from") && (yearProblem(from, to, thisYear()) || (cites.trim() && !cited))) {
      const form = event.currentTarget as HTMLFormElement;
      flushSync(() => setChecked(true));
      return form.querySelector<HTMLElement>("[aria-invalid=true]")?.focus(); // What is wrong is read out with the field.
    }
    talk.edit({ scope, narrow: keepFor(scope, { ...narrow, from: number(from), to: number(to), cites: cited }) });
    onClose();
  };
  const clear = () => {
    talk.edit({ scope: "all", narrow: {} });
    onClose();
  };

  return (
    <form className={styles.form} onSubmit={use} noValidate>
      <fieldset>
        <legend>Where to search</legend>
        <div className={`choices ${styles.choices}`}>
          {(Object.keys(SCOPES) as Scope[]).map((name) => (
            <label key={name}>
              <input type="radio" name={`${group}-scope`} checked={scope === name} onChange={() => setScope(name)} {...(scope === name && { "data-first": "" })} />
              {SCOPES[name].label}
            </label>
          ))}
        </div>
      </fieldset>

      {scope === "all" && <p className="field-hint">Choose one kind of source to narrow it further. Acts, judgments and reports each have limits of their own.</p>}

      {fields.includes("acts") && (
        <fieldset>
          <legend>Which Acts</legend>
          <p className="field-hint">With none ticked, all of them are searched.</p>
          <div className={styles.acts}>
            {ACTS_COVERED.map(({ code, title }) => (
              <label key={code}>
                <input type="checkbox" checked={acts.includes(code)} onChange={({ target }) => change({ acts: target.checked ? [...acts, code] : acts.filter((other) => other !== code) })} />
                {title}
              </label>
            ))}
          </div>
        </fieldset>
      )}

      {fields.includes("court") && (
        <fieldset>
          <legend>Court</legend>
          <div className={styles.courts}>
            {([undefined, ...Object.keys(COURTS)] as (Court | undefined)[]).map((court) => (
              <label key={court ?? "both"}>
                <input type="radio" name={`${group}-court`} checked={narrow.court === court} onChange={() => change({ court })} />
                <span>{court ? COURTS[court].label : "Both"}{court && <small>{COURTS[court].covers}</small>}</span>
              </label>
            ))}
          </div>
        </fieldset>
      )}

      {fields.includes("from") && (
        <fieldset>
          <legend>Years <span className="muted">(optional)</span></legend>
          <div className={styles.years}>
            <input className="input" aria-label="First year" inputMode="numeric" maxLength={4} placeholder={`${FIRST_YEAR}`} value={from} aria-invalid={!!wrongYears} aria-describedby={yearsHint} onChange={(event) => setFrom(event.target.value.trim())} />
            <span>to</span>
            <input className="input" aria-label="Last year" inputMode="numeric" maxLength={4} placeholder={`${thisYear()}`} value={to} aria-invalid={!!wrongYears} aria-describedby={yearsHint} onChange={(event) => setTo(event.target.value.trim())} />
          </div>
          <p id={yearsHint} className={wrongYears ? "field-error" : "sr-only"}>{wrongYears || "The year in which the judgment was given."}</p>
        </fieldset>
      )}

      {fields.includes("cites") && <CitedSection text={cites} onText={setCites} onChoose={(ref) => setCites(refText(ref))} problem={wrongSection} />}

      {fields.includes("subject") && (
        <div className="field">
          <label htmlFor={subjectId}>Subject</label>
          <select id={subjectId} className="input" value={narrow.subject ?? ""} onChange={({ target }) => change({ subject: (target.value || undefined) as Subject | undefined })}>
            <option value="">All subjects</option>
            {(Object.keys(SUBJECTS) as Subject[]).map((subject) => <option key={subject} value={subject}>{SUBJECTS[subject]}</option>)}
          </select>
        </div>
      )}

      <div className="actions">
        <button type="submit" className="btn btn-primary">Use these filters</button>
        {scope !== "all" && <button type="button" className="btn" onClick={clear}>Search everything</button>}
      </div>
    </form>
  );
}

/** Where the next questions are searched. It stays that way until it is changed, and stands beside the question. */
export function Filters({ open, onClose }: { open: boolean; onClose: () => void }) {
  return <Dialog title="Filters" open={open} onClose={onClose}><Form onClose={onClose} /></Dialog>;
}
