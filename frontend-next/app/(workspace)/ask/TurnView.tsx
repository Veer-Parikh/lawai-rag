"use client";

import { type ReactNode, useMemo, useState } from "react";
import type { ChatFound, SearchResponse } from "../../api";
import { domainOf } from "../../_lib/acts";
import { talk, type Turn, useAsk, useCompletes } from "../../_lib/conversation";
import { useSectionIndex } from "../../_lib/data";
import { isNarrowed, SCOPES, scopeWords } from "../../_lib/filters";
import { readings, sameSearch } from "../../_lib/follow-up";
import { searchedAs } from "../../_lib/inspect";
import { usePrinting } from "../../_lib/media";
import { toSavedAnswer } from "../../_lib/saved-answer";
import { nameAct, parseSection } from "../../_lib/sections";
import { verdict } from "../../_lib/status";
import { foundOf } from "../../_lib/written";
import { Loading, Note, Problem } from "../../_components/basics";
import { Answer } from "../../_components/Answer";
import { CopyButton } from "../../_components/CopyButton";
import { Plate } from "../../_components/Plate";
import { sourceId, Sources, useAuthorities } from "../../_components/Sources";
import styles from "./ask.module.css";
import { ago, HowFound } from "./HowFound";
import { Rate } from "./Rate";
import { SaveDialog } from "./SaveDialog";

/** Whatever asks again stands in the old answer and goes away with it, so the focus moves to the question, which stays. */
function askAgain({ id }: Turn, patch?: Partial<Turn>, fresh?: boolean) {
  document.getElementById(id)?.querySelector("h2")?.focus({ preventScroll: true });
  talk.again(id, patch, fresh);
}

const MASKED: Record<string, string> = { phone: "a phone number", email: "an e-mail address", aadhaar: "an Aadhaar number", pan: "a PAN" };

/** Personal numbers never reach the search or the language model. */
function Masked({ kinds }: { kinds: readonly string[] }) {
  if (kinds.length === 0) return null;
  const names = kinds.map((kind) => MASKED[kind] ?? "personal data");
  const list = names.length === 1 ? `${names[0]} was` : `${names.slice(0, -1).join(", ")} and ${names.at(-1)} were`;
  return <p className={styles.readAs}>{list.replace(/^./, (first) => first.toUpperCase())} taken out of the question before anything was searched.</p>;
}

/** What the question was taken to mean, whenever that is not what was typed. */
function ReadAs({ turn, result }: { turn: Turn; result: SearchResponse }) {
  const completedHere = useCompletes() && turn.sent !== turn.question;
  const full = searchedAs(turn.sent, result);
  if (sameSearch(full, turn.question)) return null;
  return (
    <p className={styles.readAs}>
      Read as “{full}”{completedHere && <> <button type="button" className="link" onClick={() => askAgain(turn, { sent: turn.question })}>Search it as typed</button></>}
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

/** Why there is no answer, only what was found. */
function Unwritten({ turn }: { turn: Turn }) {
  const { unwritten } = turn;
  if (!unwritten || unwritten.kind === "not_configured") return null;
  if (unwritten.kind === "quota") return <Note>{unwritten.message}</Note>;
  return <Problem error={unwritten.message} retry={() => askAgain(turn)} />;
}

/** How old the answer is, or the search, if either was stored. */
function Kept({ turn, result }: { turn: Turn; result: SearchResponse }) {
  const stored = turn.written?.source === "cache";
  if (!stored && !result.cache) return null;
  return (
    <p className={styles.kept}>
      {stored ? "Written " : result.cache?.layer === "semantic" ? "Found for a question in slightly different words, " : "Found "}{ago((stored ? turn.written?.age_s : result.cache?.age_s) ?? 0)}.{" "}
      <button type="button" className="link" onClick={() => askAgain(turn, {}, true)}>{stored ? "Search and write it again" : "Search again"}</button>
    </p>
  );
}

function Result({ turn, result, before, beside, pointed }: { turn: Turn; result: ChatFound; before: SearchResponse | null; beside: boolean; pointed: number | null }) {
  const [saving, setSaving] = useState(false);
  const [open, setOpen] = useState<number | null>(null);
  const [below, setBelow] = useState(false);
  const printing = usePrinting();
  const found = useMemo(() => foundOf(result, turn.written), [result, turn.written]);
  const list = useAuthorities(found);
  const { state } = verdict(found);
  const writing = turn.state === "writing";
  const answered = state !== "clarify" && state !== "refused";
  const done = answered && !writing;
  const scope = beside && !printing ? "source" : turn.id;
  const full = searchedAs(turn.sent, result); // what is taken away from here has to stand alone

  const copied = () => {
    const { answer, citations } = toSavedAnswer(found, turn);
    return [full, answer, citations.map(({ text }) => text).join("\n"), found.written?.disclaimer].filter(Boolean).join("\n\n");
  };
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
      <Masked kinds={result.guardrails.masked} />
      <Unwritten turn={turn} />
      <Answer found={found} list={list} asOf={result.plan.as_of} scope={scope} onCite={cite} writing={writing ? turn.id : undefined}>
        {!answered && <WhichAct question={full} />}
        {!answered && <WhichSection question={turn.sent} before={before} />}
        {state === "abstained" && turn.scope !== "all" && (
          <p>
            Only {SCOPES[turn.scope].what} were searched{isNarrowed(turn.narrow) && ", within your filters"}.{" "}
            <span className="no-print">
              {isNarrowed(turn.narrow) && <><button type="button" className="link" onClick={() => askAgain(turn, { narrow: {} })}>Search without the filters</button> or </>}
              <button type="button" className="link" onClick={() => askAgain(turn, { scope: "all", narrow: {} })}>{isNarrowed(turn.narrow) ? "search everything" : "Search everything"}</button>
            </span>
          </p>
        )}
        {turn.unwritten?.kind === "not_configured" && (
          <p className={styles.kept}>{result.answer ? "Nothing more was written about it" : "No answer was written from them"}, because this service has no language model.</p>
        )}
        {turn.written?.state === "withheld" && <p className={styles.kept}><button type="button" className="link" onClick={() => askAgain(turn)}>Have it written again</button></p>}
        <Kept turn={turn} result={result} />
      </Answer>
      {answered && (
        <div className={`actions ${styles.after}`}>
          {list.length > 0 && (beside ? (
            <button type="button" className="btn btn-small" aria-pressed={pointed !== null || undefined} onClick={() => talk.point(turn.id, null)}>{list.length === 1 ? "1 source" : `${list.length} sources`}</button>
          ) : (
            <button type="button" className="btn btn-small" aria-expanded={below} onClick={() => setBelow(!below)}>{below ? "Hide the sources" : list.length === 1 ? "Show the source" : `Show ${list.length} sources`}</button>
          ))}
          {done && <button type="button" className="btn btn-small" onClick={() => setSaving(true)}>Save to a matter</button>}
          {done && <CopyButton text={copied}>Copy</CopyButton>}
          {done && <Rate turn={turn} list={list} />}
        </div>
      )}
      {printing && answered && <Sources list={list.filter(({ used }) => used)} asOf={result.plan.as_of} scope={scope} open="all" />}
      {!printing && !beside && below && <Sources list={list} asOf={result.plan.as_of} scope={scope} open={open} onOpen={setOpen} />}
      {done && <HowFound turn={turn} result={result} />}
      <SaveDialog id={turn.id} open={saving} onClose={() => setSaving(false)} asked={{ ...turn, question: full }} found={found} />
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
        <h2 tabIndex={-1}>{turn.question}</h2>
        {where && <p>{where}</p>}
      </div>
      <div className={styles.reply}>
        {turn.state === "asking" && <div className={styles.searching}><Loading label="Searching" /><p>Reading the records, the Acts and the judgments</p></div>}
        {turn.state === "failed" && <Problem error={turn.error} retry={() => askAgain(turn)} />}
        {turn.state === "stopped" && <p className="muted">{turn.result ? "Stopped before the answer was complete, so nothing of it counts." : "Stopped."} <button type="button" className="link" onClick={() => askAgain(turn)}>Ask it again</button></p>}
        {turn.result && <Result turn={turn} result={turn.result} before={before} beside={beside} pointed={pointed} />}
      </div>
      {children}
    </article>
  );
}
