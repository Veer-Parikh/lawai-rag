"use client";

import { X } from "@phosphor-icons/react/dist/ssr";
import { useEffect, useRef } from "react";
import type { SearchResponse } from "../../api";
import { lastUseful, talk, type Turn, useAsk, useTalk } from "../../_lib/conversation";
import { PLAIN, type Question } from "../../_lib/filters";
import { nextQuestions } from "../../_lib/follow-up";
import { useMedia } from "../../_lib/media";
import { verdict } from "../../_lib/status";
import { NotAvailable, Problem } from "../../_components/basics";
import { Composer, focusComposer } from "../../_components/Composer";
import { sourceId, Sources, useAuthorities } from "../../_components/Sources";
import styles from "./ask.module.css";
import { TurnView } from "./TurnView";

/** Room for the sources beside the conversation. Without it they open below their answer. */
const BESIDE = "(min-width: 1180px)";

/** One question for each thing that can be asked. All of them were tried against the corpus. */
const EXAMPLES = [
  ["Look up a section", "What does section 302 IPC say?"],
  ["Find what replaced it", "Which BNS section replaced section 420 IPC?"],
  ["See what changed", "What changed between CrPC 154 and BNSS 173?"],
  ["Check a date", "Is section 497 IPC still in force?"],
  ["Describe the facts", "Woman dies within seven years of marriage after dowry demands"],
  ["Find judgments", "Supreme Court on conviction based on circumstantial evidence"],
] as const;

function Start() {
  const ask = useAsk();
  return (
    <div className={styles.start}>
      <h1 className="title">What do you want to know?</h1>
      <p className="lede">Ask about a section, a change, a date or a case, or describe the facts. You can go on asking about what was found.</p>
      <dl className={styles.examples} aria-label="Examples">
        {EXAMPLES.map(([kind, question]) => (
          <div key={kind}>
            <dt>{kind}</dt>
            <dd><button type="button" onClick={() => ask({ question, ...PLAIN })}>{question}</button></dd>
          </div>
        ))}
      </dl>
      <NotAvailable feature="answers" />
    </div>
  );
}

function SourcePanel({ turn, source }: { turn: Turn & { result: SearchResponse }; source: number | null }) {
  const list = useAuthorities(turn.result);
  const panel = useRef<HTMLElement>(null);
  const at = source === null ? 0 : list.findIndex((authority, index) => (authority.number ?? -index - 1) === source);
  const open = at < 0 ? null : at;
  useEffect(() => {
    if (source === null) panel.current?.scrollTo({ top: 0 });
    else if (open !== null && list[open]) document.getElementById(sourceId("source", list[open], open))?.scrollIntoView({ block: "start" });
  }, [turn.id, source, open, list]);
  return (
    <aside ref={panel} className={`${styles.panel} no-print`} aria-label="Sources">
      <div className={styles.panelHead}>
        <h2 className="heading">{list.length === 1 ? "1 source" : `${list.length} sources`}</h2>
        <p>{turn.sent}</p>
      </div>
      {verdict(turn.result).state === "abstained" && <p className={styles.caution}>This was found, but it does not support an answer. It is here so that you can judge it.</p>}
      <Sources list={list} asOf={turn.result.plan.as_of} scope="source" open={open} onOpen={(index) => talk.point(turn.id, index === null ? NONE : list[index].number ?? -index - 1)} />
    </aside>
  );
}

/** No source has this number: all of them are closed. */
const NONE = 0;

function Next({ questions, onAsk }: { questions: string[]; onAsk: (question: Partial<Question>) => void }) {
  if (questions.length === 0) return null;
  return (
    <ul className={styles.next} aria-label="Go on with">
      {questions.map((question) => <li key={question}><button type="button" onClick={() => onAsk({ question })}>{question}</button></li>)}
    </ul>
  );
}

export function Ask() {
  const { conversation, shown, busy } = useTalk();
  const ask = useAsk();
  const beside = useMedia(BESIDE);
  const turns = conversation?.turns ?? [];
  const last = turns.at(-1);
  const pointed = turns.find((turn) => turn.id === shown?.turn);
  // An answer without sources leaves the ones of the answer before it on the wall, so that the text does not jump about.
  const withSources = turns.slice(0, pointed ? turns.indexOf(pointed) + 1 : 0).findLast(({ result }) => result && result.citations.length + result.evidence.length > 0);
  const panel = beside && withSources ? (withSources as Turn & { result: SearchResponse }) : null;

  // A new question goes to the top of the window, so that its answer grows downwards from there.
  const seen = useRef<string | null>(null);
  useEffect(() => {
    if (!last || seen.current === last.id) return;
    const first = seen.current === null && turns.length === 1;
    seen.current = last.id;
    if (first) window.scrollTo({ top: 0 });
    else document.getElementById(last.id)?.scrollIntoView({ block: "start" });
  }, [last, turns.length]);

  return (
    <div className={styles.room} data-panel={panel ? "" : undefined}>
      <div className={styles.thread}>
        <div className={styles.turns}>
          {!conversation ? <Start /> : (
            <>
              <div className={`${styles.top} no-print`}>
                <h1 className="sr-only">Conversation</h1>
                <button type="button" className="link" onClick={() => { talk.begin(); focusComposer(); }}>New question</button>
                <button type="button" className={styles.close} onClick={() => talk.forget(conversation.id)} title="Forget this conversation"><X size={16} aria-hidden="true" />Forget it</button>
              </div>
              {turns.map((turn, index) => (
                <TurnView
                  key={turn.id} turn={turn} before={lastUseful(turns.slice(0, index))} beside={beside}
                  pointed={panel?.id === turn.id && shown?.turn === turn.id ? shown.source : null} marked={turns.length > 1 && panel?.id === turn.id}
                >
                  {turn === last && turn.result && <Next questions={nextQuestions(turn.result, turns.flatMap((item) => [item.question, item.sent]))} onAsk={ask} />}
                </TurnView>
              ))}
            </>
          )}
        </div>
        <div className={styles.dock}>
          <Composer first placeholder={conversation ? "Go on asking" : "A section, a change, a case or the facts"} />
          <p>Not legal advice. Questions are not saved unless you save them.</p>
        </div>
      </div>
      {panel && <SourcePanel turn={panel} source={shown?.turn === panel.id ? shown.source : null} />}
      <p className="sr-only" role="status">{busy ? "Searching" : last?.state === "answered" && last.result ? `Answered. ${verdict(last.result).title}` : ""}</p>
      {last?.state === "failed" && <div className="sr-only"><Problem error={last.error} /></div>}
    </div>
  );
}
