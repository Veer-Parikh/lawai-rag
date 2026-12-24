"use client";

import { type ReactNode, useState } from "react";
import type { SearchResponse } from "../../api";
import { domainOf } from "../../_lib/acts";
import { talk, type Turn, useAsk } from "../../_lib/conversation";
import { useSectionIndex } from "../../_lib/data";
import { isNarrowed, SCOPES, scopeWords } from "../../_lib/filters";
import { readings, sameSearch } from "../../_lib/follow-up";
import { toSavedAnswer } from "../../_lib/saved-answer";
import { nameAct, parseSection } from "../../_lib/sections";
import { verdict } from "../../_lib/status";
import { Loading, NotAvailable, Problem } from "../../_components/basics";
import { Answer } from "../../_components/Answer";
import { CopyButton } from "../../_components/CopyButton";
import { Plate } from "../../_components/Plate";
import { sourceId, Sources, useAuthorities } from "../../_components/Sources";
import styles from "./ask.module.css";
import { HowFound } from "./HowFound";
import { SaveDialog } from "./SaveDialog";

const ago = (seconds: number) => (seconds < 90 ? "a moment ago" : seconds < 5_400 ? `${Math.round(seconds / 60)} minutes ago` : `${Math.round(seconds / 3_600)} hours ago`);

/** What the question was taken to mean, whenever that is not what was typed. */
function ReadAs({ turn, result }: { turn: Turn; result: SearchResponse }) {
  const rewritten = result.plan.steps.some((step) => step.name === "rewrite") ? result.plan.text : "";
  const text = rewritten || (turn.sent !== turn.question ? turn.sent : "");
  if (!text || sameSearch(text, turn.question)) return null;
  return (
    <p className={styles.readAs}>
      Read as “{text}”{turn.sent !== turn.question && <> <button type="button" className="link" onClick={() => talk.again(turn.id, { sent: turn.question })}>Search it as typed</button></>}
    </p>
  );
}

/** "Section 302" is in four Acts. The reader picks one; the page never guesses. */
function WhichAct({ question }: { question: string }) {
  const ask = useAsk();
  const { code, section } = parseSection(question);
  const index = useSectionIndex();
  const acts = section && !code ? index.filter((entry) => entry.section === section) : [];
  if (acts.length === 0) return null;
  return (
    <ul className={styles.which}>
      {acts.map((entry) => (
        <li key={entry.code}>
          <button type="button" onClick={() => ask({ question: nameAct(question, entry.code) })}>
            <Plate big={entry.section} small={entry.code} domain={domainOf(entry.code)} withdrawn={false} quiet={false} />
            <span><span className="sr-only">{entry.code} {entry.section}, </span>{entry.heading}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

/** "Is it bailable?" after an answer about two sections. */
function WhichSection({ question, before }: { question: string; before: SearchResponse | null }) {
  const ask = useAsk();
  const list = readings(question, before);
  if (list.length === 0) return null;
  return (
    <ul className={styles.next} aria-label="What did you mean?">
      {list.map((reading) => <li key={reading}><button type="button" onClick={() => ask({ question: reading })}>{reading}</button></li>)}
    </ul>
  );
}

function Result({ turn, result, before, beside, pointed }: { turn: Turn; result: SearchResponse; before: SearchResponse | null; beside: boolean; pointed: number | null }) {
  const [saving, setSaving] = useState(false);
  const [open, setOpen] = useState<number | null>(null);
  const [below, setBelow] = useState(false);
  const list = useAuthorities(result);
  const { state } = verdict(result);
  const answered = state !== "clarify" && state !== "refused";
  const scope = beside ? "source" : turn.id;

  const cite = (number: number) => {
    talk.point(turn.id, number);
    if (beside) return;
    const index = list.findIndex((authority) => authority.number === number);
    setBelow(true);
    setOpen(index);
    requestAnimationFrame(() => document.getElementById(sourceId(scope, list[index], index))?.scrollIntoView({ block: "start" }));
  };

  return (
    <>
      <ReadAs turn={turn} result={result} />
      <Answer found={result} list={list} scope={scope} onCite={cite}>
        {!answered && <WhichAct question={turn.sent} />}
        {!answered && <WhichSection question={turn.sent} before={before} />}
        {state === "abstained" && turn.scope !== "all" && (
          <p>
            Only {SCOPES[turn.scope].what} were searched{isNarrowed(turn.narrow) && ", within your filters"}.{" "}
            {isNarrowed(turn.narrow) && <><button type="button" className="link" onClick={() => talk.again(turn.id, { narrow: {} })}>Search without the filters</button> or </>}
            <button type="button" className="link" onClick={() => talk.again(turn.id, { scope: "all", narrow: {} })}>{isNarrowed(turn.narrow) ? "search everything" : "Search everything"}</button>
          </p>
        )}
        {result.cache && (
          <p className={styles.kept}>
            {result.cache.layer === "semantic" ? "Found for a question in slightly different words, " : "Found "}{ago(result.cache.age_s)}.{" "}
            <button type="button" className="link" onClick={() => talk.again(turn.id, {}, true)}>Search again</button>
          </p>
        )}
      </Answer>
      {answered && (
        <div className={`actions ${styles.after}`}>
          {list.length > 0 && (beside ? (
            <button type="button" className="btn btn-small" aria-pressed={pointed !== null || undefined} onClick={() => talk.point(turn.id, null)}>{list.length === 1 ? "1 source" : `${list.length} sources`}</button>
          ) : (
            <button type="button" className="btn btn-small" aria-expanded={below} onClick={() => setBelow(!below)}>{below ? "Hide the sources" : list.length === 1 ? "Show the source" : `Show ${list.length} sources`}</button>
          ))}
          <button type="button" className="btn btn-small" onClick={() => setSaving(true)}>Save to a matter</button>
          <CopyButton text={() => `${turn.sent}\n\n${toSavedAnswer(result, turn).answer}\n\n${result.citations.map(({ number, text }) => `[${number}] ${text}`).join("\n")}`}>Copy</CopyButton>
        </div>
      )}
      {!beside && below && <Sources list={list} asOf={result.plan.as_of} scope={scope} open={open} onOpen={setOpen} />}
      {answered && (
        <HowFound turn={turn} result={result}><NotAvailable feature="feedback" /></HowFound>
      )}
      <SaveDialog open={saving} onClose={() => setSaving(false)} asked={{ ...turn, question: turn.sent }} result={result} />
    </>
  );
}

type Props = {
  turn: Turn;
  /** The result of the question before this one. */
  before: SearchResponse | null;
  beside: boolean;
  pointed: number | null;
  /** Its sources are the ones beside the conversation. */
  marked: boolean;
  children?: ReactNode;
};

export function TurnView({ turn, before, beside, pointed, marked, children }: Props) {
  const where = scopeWords(turn);
  return (
    <article id={turn.id} className={styles.turn} data-marked={marked || undefined}>
      <div className={styles.question}>
        <h2>{turn.question}</h2>
        {where && <p>{where}</p>}
      </div>
      <div className={styles.reply}>
        {turn.state === "asking" && <div className={styles.searching}><Loading label="Searching" /><p>Reading the records, the Acts and the judgments</p></div>}
        {turn.state === "failed" && <Problem error={turn.error} retry={() => talk.again(turn.id)} />}
        {turn.state === "stopped" && <p className="muted">Stopped. <button type="button" className="link" onClick={() => talk.again(turn.id)}>Ask it again</button></p>}
        {turn.result && <Result turn={turn} result={turn.result} before={before} beside={beside} pointed={pointed} />}
      </div>
      {children}
    </article>
  );
}
