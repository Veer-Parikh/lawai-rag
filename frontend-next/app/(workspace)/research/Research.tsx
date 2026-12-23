"use client";

import { useState, useSyncExternalStore } from "react";
import type { SearchResponse } from "../../api";
import { ACT } from "../../_lib/acts";
import { useSectionIndex } from "../../_lib/data";
import { longDate } from "../../_lib/dates";
import { type Question, research, SCOPES } from "../../_lib/research";
import { nameAct, parseSection } from "../../_lib/sections";
import { verdict } from "../../_lib/status";
import { Loading, NotAvailable, Note, Problem } from "../../_components/basics";
import { Findings } from "../../_components/Findings";
import { Composer } from "./Composer";
import { HowFound } from "./HowFound";
import styles from "./research.module.css";
import { SaveDialog } from "./SaveDialog";

/** One question for each thing the service can do. All of them were tried against the corpus. */
const EXAMPLES = [
  ["Look up a section", "What does section 302 IPC say?"],
  ["Find what replaced it", "Which BNS section replaced section 420 IPC?"],
  ["See what changed", "What changed between CrPC 154 and BNSS 173?"],
  ["Check a date", "Is section 497 IPC still in force?"],
  ["Describe the facts", "Woman dies within seven years of marriage after dowry demands"],
  ["Find judgments", "Supreme Court on conviction based on circumstantial evidence"],
] as const;

const ask = (question: Partial<Question>) => {
  window.scrollTo({ top: 0 });
  void research.ask(question);
};

function Recent({ recent, asked }: { recent: Question[]; asked: Question | null }) {
  const others = recent.filter((question) => question.question !== asked?.question);
  if (others.length === 0) return null;
  return (
    <section className="section no-print" aria-labelledby="recent-title">
      <div className="section-head"><h2 id="recent-title">Asked before</h2><p className="muted">Kept until you close this tab, and nowhere else.</p></div>
      <ul className={styles.lines}>
        {others.map((question) => (
          <li key={`${question.question}${question.scope}${question.asOf}`}>
            <button type="button" onClick={() => ask(question)}>{question.question}</button>
            <span className="muted">{[question.scope !== "all" && SCOPES[question.scope].label, question.asOf && `as on ${longDate(question.asOf)}`].filter(Boolean).join(", ")}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Start({ recent }: { recent: Question[] }) {
  return (
    <>
      <dl className={styles.examples} aria-label="Examples">
        {EXAMPLES.map(([kind, question]) => (
          <div key={kind}>
            <dt>{kind}</dt>
            <dd><button type="button" onClick={() => ask({ question, scope: "all", asOf: null })}>{question}</button></dd>
          </div>
        ))}
      </dl>
      <NotAvailable feature="answers" />
      <Recent recent={recent} asked={null} />
    </>
  );
}

/** "Section 302" is in four Acts. The reader picks one; the page never guesses. */
function WhichAct({ question }: { question: string }) {
  const { code, section } = parseSection(question);
  const index = useSectionIndex();
  const acts = section && !code ? index.filter((entry) => entry.section === section) : [];
  if (acts.length === 0) return null;
  return (
    <ul className={styles.which}>
      {acts.map((entry) => (
        <li key={entry.code}>
          <button type="button" onClick={() => ask({ question: nameAct(question, entry.code) })}>
            <strong>{ACT[entry.code].spoken} {entry.section}</strong>
            <span>{entry.heading}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

const ago = (seconds: number) => (seconds < 90 ? "a moment ago" : seconds < 5_400 ? `${Math.round(seconds / 60)} minutes ago` : `${Math.round(seconds / 3_600)} hours ago`);

function Result({ asked, result }: { asked: Question; result: SearchResponse }) {
  const [saving, setSaving] = useState(false);
  const { state } = verdict(result);
  const asOf = result.plan.as_of;
  const rewritten = result.plan.steps.some((step) => step.name === "rewrite") ? result.plan.text : "";
  const answered = state !== "clarify" && state !== "refused";
  return (
    <>
      {rewritten && <Note>Understood as: {rewritten}</Note>}
      <Findings found={result} asOf={asOf} actions={answered && <button type="button" className="btn" onClick={() => setSaving(true)}>Save to a matter</button>}>
        {result.cache && (
          <p className={`${styles.kept} no-print`}>
            {result.cache.layer === "semantic" ? "This was found for a question in slightly different words, " : "This was found "}{ago(result.cache.age_s)}.{" "}
            <button type="button" className="link" onClick={() => void research.ask({}, true)}>Search again</button>
          </p>
        )}
        {state === "clarify" && <WhichAct question={asked.question} />}
        {state === "abstained" && asked.scope !== "all" && (
          <p className={styles.kept}>Only {SCOPES[asked.scope].label.toLowerCase()} were searched. <button type="button" className="link" onClick={() => ask({ scope: "all" })}>Search everything</button></p>
        )}
      </Findings>
      {answered && (
        <div className={styles.after}>
          <HowFound asked={asked} result={result} />
          <NotAvailable feature="feedback" />
        </div>
      )}
      <SaveDialog open={saving} onClose={() => setSaving(false)} question={asked.question} asOf={asOf} result={result} />
    </>
  );
}

export function Research() {
  const state = useSyncExternalStore(research.subscribe, research.read, research.readOnServer);
  const { asked, result, error, busy, recent } = state;
  return (
    <>
      <Composer state={state} />
      <div className={styles.body}>
        {busy && (
          <div className={styles.searching}>
            <Loading label="Searching" />
            <p>Searching. Ranking the passages takes a few seconds.</p>
          </div>
        )}
        <Problem error={error} retry={() => void research.ask()} />
        {asked && result && <Result key={JSON.stringify(asked)} asked={asked} result={result} />}
        {!asked ? <Start recent={recent} /> : !busy && <Recent recent={recent} asked={asked} />}
      </div>
    </>
  );
}
