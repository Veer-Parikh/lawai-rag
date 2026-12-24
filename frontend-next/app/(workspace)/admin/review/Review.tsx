"use client";

import { CaretDown } from "@phosphor-icons/react/dist/ssr";
import Link from "next/link";
import { type FormEvent, type ReactNode, useEffect, useId, useMemo, useRef, useState } from "react";
import { type Decision, decideReport, makeTestCase, type Report, type ReportStatus } from "../../../api";
import { refreshReports, useReports, useSectionIndex } from "../../../_lib/data";
import { dateAndTime, shortDate } from "../../../_lib/dates";
import { sectionOf } from "../../../_lib/evidence";
import { PROBLEMS } from "../../../_lib/feedback";
import { placeHref, placeName } from "../../../_lib/inspect";
import { proseOf } from "../../../_lib/prose";
import { notACase, placeOf, readPlaces, typedPlace } from "../../../_lib/review";
import { sameSection } from "../../../_lib/sections";
import { forgetUnsent, hasUnsent, useUnsent } from "../../../_lib/unsent";
import type { Sign } from "../../../_lib/status";
import { CiteLink, Prose } from "../../../_components/Answer";
import { BusyButton, Empty, Loading, Problem, StatusTag, Tag } from "../../../_components/basics";
import { Confirm } from "../../../_components/Dialog";
import admin from "../admin.module.css";
import styles from "./review.module.css";

const STATUS: Record<ReportStatus, { label: string; one: string; sign: Sign; none: string; then: string }> = {
  open: { label: "Open", one: "Open", sign: "open", none: "Nothing to look at", then: "When a researcher reports a problem with an answer, it arrives here." },
  confirmed: { label: "Confirmed", one: "Confirmed", sign: "full", none: "Nothing has been confirmed", then: "Reports that you confirm stay here until they become test cases." },
  dismissed: { label: "Dismissed", one: "Dismissed", sign: "barred", none: "Nothing has been dismissed", then: "Reports that you dismiss are kept here with your note." },
  promoted: { label: "Test cases", one: "Test case", sign: "square", none: "No test cases yet", then: "A confirmed report can become one, if its question was shared." },
};
const LISTS = Object.keys(STATUS) as ReportStatus[];

const OUTCOME: Record<string, string> = {
  answered: "An answer was shown",
  withheld: "The answer was withheld",
  abstained: "No answer, for want of evidence",
  clarify: "A detail was asked for",
  refused: "The question was refused",
};
const MATCH: Record<string, string> = { HIGH: "Matched the question well", MEDIUM: "Matched, with points to check", LOW: "Not enough to answer" };

/** What a search should find, by name. The heading shows whether the number is the one that was meant. */
function Expected({ anchors, abstain }: { anchors: readonly string[]; abstain: boolean }) {
  const index = useSectionIndex();
  if (abstain) return <p>There must be no answer.</p>;
  return (
    <ul className={styles.expected}>
      {anchors.map((anchor) => {
        const ref = sectionOf(anchor);
        const heading = ref && index.length > 0 ? (index.find((entry) => sameSection(entry, ref))?.heading ?? "No section with this number is known here.") : "";
        return <li key={anchor}><strong>{placeName(anchor)}</strong>{heading && ` ${heading}`}</li>;
      })}
    </ul>
  );
}

/** What the researcher saw and wrote. `expect` takes a source over into what should have been found. */
function Reported({ report, expect }: { report: Report; expect?: (anchor: string) => void }) {
  const { comment, answer, sources, state, tier, model, prompt_version: prompt, config_hash: config, query_hash: hash } = report;
  const number = (at: number) => `report-${report.id}-${at}`;
  const facts: [string, ReactNode][] = [
    ["Outcome", state ? (OUTCOME[state] ?? state) : "Passages were shown, without an answer"],
    ["Evidence", tier && (MATCH[tier] ?? tier)],
    ["Written by", model && `${model}, with the instructions ${prompt}`],
    ["Settings", config && <span className="mono">{config}</span>],
    ["Question in the logs", <span key="hash" className="mono">{hash}</span>],
  ];
  return (
    <div className={styles.reported}>
      <section>
        <h4>In their words</h4>
        {comment ? <p className={styles.comment}>{comment}</p> : <p className="muted">Nothing was written.</p>}
      </section>
      {answer && (
        <section className={styles.answer}>
          <h4>The answer</h4>
          <Prose blocks={proseOf(answer, sources.map((_, index) => index + 1), () => false)} cite={(at) => <CiteLink number={at} href={`#${number(at)}`} />} />
        </section>
      )}
      <section>
        <h4>{sources.length ? "Its sources" : "It had no sources"}</h4>
        <ol className={styles.sources}>
          {sources.map(({ label, anchor, status }, index) => {
            const href = placeHref(anchor);
            const place = placeOf(anchor);
            return (
              <li key={index} id={number(index + 1)}>
                <span className={styles.number}>{index + 1}</span>
                <div>
                  <p>{href ? <Link href={href}><strong>{label}</strong></Link> : <strong>{label}</strong>}</p>
                  {anchor && !anchor.startsWith("act:") && <p className="muted">{placeName(anchor)}</p>}
                </div>
                {status ? <StatusTag status={status} /> : <span className="muted">Named only</span>}
                {expect && <span>{place && <button type="button" className="link" onClick={() => expect(place)}>Expect this<span className="sr-only">: {label}</span></button>}</span>}
              </li>
            );
          })}
        </ol>
      </section>
      <dl className={styles.facts}>
        {facts.map(([name, value]) => value && <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
      </dl>
    </div>
  );
}

type Draft = { places: string; abstain: boolean; note: string };
type FormProps = { report: Report; draft: Draft; change: (part: Partial<Draft>) => void; onDecided: (report: Report) => void; onCancel?: () => void };

function DecisionForm({ report, draft: { places, abstain, note }, change, onDecided, onCancel }: FormProps) {
  const [busy, setBusy] = useState<Decision["status"] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [pressed, setPressed] = useState(false);
  const field = useRef<HTMLInputElement>(null);
  const { anchors, unread } = useMemo(() => readPlaces(places), [places]);
  const [placesId, hintId, unreadId, noteId] = [useId(), useId(), useId(), useId()];
  const wrong = pressed && !abstain && unread.length > 0;

  const decide = async (status: Decision["status"]) => {
    setPressed(status === "confirmed");
    if (status === "confirmed" && !abstain && unread.length > 0) return field.current?.focus();
    setBusy(status);
    setError(null);
    // What is expected counts only for a problem that is real, and only if the question is known.
    const expected = status === "confirmed" && report.question ? { expected_anchors: abstain ? [] : anchors, must_abstain: abstain } : {};
    try {
      onDecided(await decideReport(report.id, { status, reviewer_note: note.trim(), ...expected }));
    } catch (problem) {
      setError(problem);
      setBusy(null);
    }
  };

  return (
    <form className={styles.form} onSubmit={(event: FormEvent) => { event.preventDefault(); void decide("confirmed"); }} noValidate>
      {report.question ? (
        <fieldset className={styles.expect}>
          <legend>What should have been found?</legend>
          <p id={hintId} className="field-hint">Only for a test case. Sections and articles as you say them: BNS 103(2), Article 21. For a judgment, the address of its page.</p>
          <input
            ref={field} id={placesId} className="input" aria-label="Sections, articles and judgments" aria-describedby={wrong ? `${hintId} ${unreadId}` : hintId} aria-invalid={wrong || undefined}
            value={places} disabled={abstain} autoComplete="off" spellCheck={false} onChange={(event) => { setPressed(false); change({ places: event.target.value }); }} onBlur={() => setPressed(unread.length > 0)}
          />
          {wrong && <p id={unreadId} className="field-error">Not understood: {unread.join(", ")}. Name the Act and the number.</p>}
          {!abstain && anchors.length > 0 && <Expected anchors={anchors} abstain={false} />}
          <label className={styles.check}>
            <input type="checkbox" checked={abstain} onChange={(event) => change({ abstain: event.target.checked })} />
            Nothing: there must be no answer
          </label>
        </fieldset>
      ) : (
        <p className="muted">{notACase(report, { anchors: [], abstain: false })}</p>
      )}
      <div className="field">
        <label htmlFor={noteId}>Your note</label>
        <textarea id={noteId} className="input" rows={3} maxLength={1000} value={note} onChange={(event) => change({ note: event.target.value })} />
      </div>
      <Problem error={error} />
      <div className="actions">
        <BusyButton type="submit" className="btn btn-primary" busy={busy === "confirmed"} disabled={busy !== null && busy !== "confirmed"}>Confirm the problem</BusyButton>
        <BusyButton className="btn" busy={busy === "dismissed"} disabled={busy !== null && busy !== "dismissed"} onClick={() => decide("dismissed")}>Dismiss</BusyButton>
      </div>
      {onCancel && (
        <div className="actions">
          <BusyButton className="link" spinner={false} busy={busy === "open"} onClick={() => decide("open")}>Put it back among the open ones</BusyButton>
          <button type="button" className="link" onClick={onCancel}>Leave it as it is</button>
        </div>
      )}
    </form>
  );
}

function Decided({ report, onDecided, onChange }: { report: Report; onDecided: (report: Report) => void; onChange: () => void }) {
  const [asking, setAsking] = useState(false);
  const { status, resolved_by: by, resolved_at: at, reviewer_note: note, expected_anchors: anchors, must_abstain: abstain, case_id: testCase } = report;
  const missing = notACase(report, { anchors, abstain });
  const promote = async () => {
    const { case: made } = await makeTestCase(report.id);
    setAsking(false);
    onDecided({ ...report, status: "promoted", case_id: made.id });
  };
  return (
    <div className={styles.decided}>
      <div>
        <Tag sign={STATUS[status].sign}>{STATUS[status].one}</Tag>
        {by && <p className="muted">{by}, {dateAndTime(at)}</p>}
      </div>
      {note && <p className={styles.comment}>{note}</p>}
      {status !== "dismissed" && (abstain || anchors.length > 0) && <section><h4>What should be found</h4><Expected anchors={anchors} abstain={abstain} /></section>}
      {status === "promoted" && <p>It is in the file of test cases as <span className="mono">{testCase}</span>. A test case is never changed, so this report is closed.</p>}
      {status === "confirmed" && missing && <p className="muted">{missing}</p>}
      {status !== "promoted" && (
        <div className="actions">
          {status === "confirmed" && !missing && <button type="button" className="btn btn-primary" onClick={() => setAsking(true)}>Make it a test case</button>}
          <button type="button" className="link" onClick={onChange}>Change the decision</button>
        </div>
      )}
      <Confirm title="Make this a test case?" open={asking} onClose={() => setAsking(false)} action="Make it a test case" onConfirm={promote}>
        <div className={styles.decided}>
          <p>“{report.question}”</p>
          <section><h4>What should be found</h4><Expected anchors={anchors} abstain={abstain} /></section>
          <p>A test case is never changed or deleted.</p>
        </div>
      </Confirm>
    </div>
  );
}

const draftOf = (report: Report): Draft => ({ places: report.expected_anchors.map(typedPlace).join(", "), abstain: report.must_abstain, note: report.reviewer_note ?? "" });

function ReportItem({ report, list, startOpen, onDecided }: { report: Report; list: ReportStatus; startOpen: boolean; onDecided: (report: Report) => void }) {
  const words = `review ${report.id}`;
  const [open, setOpen] = useState(startOpen || hasUnsent(words));
  const [changing, setChanging] = useState(hasUnsent(words));
  const [draft, change] = useUnsent(words, () => draftOf(report));
  const { id, kind, question, comment, status, created_at: reported } = report;
  const deciding = status === "open" || changing;
  const panel = `report-${id}`;

  // The button that was pressed is gone with the form or with the decision. Whoever works with the keyboard goes on from what took its place.
  const decision = useRef<HTMLDivElement>(null);
  const [turned, setTurned] = useState(0);
  useEffect(() => {
    if (turned) decision.current?.focus();
  }, [turned]);
  const turn = (to: boolean) => {
    setChanging(to);
    setTurned((times) => times + 1);
  };
  const leave = () => {
    change(draftOf(report));
    forgetUnsent(words);
    turn(false);
  };
  const decided = (next: Report) => {
    forgetUnsent(words);
    onDecided(next);
    turn(false);
  };
  const expect = (anchor: string) => {
    const place = typedPlace(anchor);
    if (!readPlaces(draft.places).anchors.includes(anchor)) change({ abstain: false, places: [draft.places.trim().replace(/[,;]$/, ""), place].filter(Boolean).join(", ") });
  };

  return (
    <li className={styles.item} data-open={open || undefined}>
      <h3>
        <button type="button" className={styles.toggle} aria-expanded={open} aria-controls={open ? panel : undefined} onClick={() => setOpen(!open)}>
          <span className={styles.kind}>{PROBLEMS[kind]?.label ?? kind}</span>
          <span className={styles.asked}>
            <span data-unshared={!question || undefined}>{question ?? "The question was not shared"}</span>
            {!open && comment && <span className={styles.glance}>{comment.split("\n")[0]}</span>}
          </span>
          {status !== list && <Tag sign={STATUS[status].sign}>{STATUS[status].one}</Tag>}
          <span className={styles.date}>{shortDate(reported)}</span>
          <CaretDown size={18} aria-hidden="true" />
        </button>
      </h3>
      {open && (
        <div id={panel} className={styles.panel}>
          <Reported report={report} expect={deciding && question ? expect : undefined} />
          <div ref={decision} className={styles.decision} tabIndex={-1} role="group" aria-label={deciding ? "Decide" : "The decision"}>
            {deciding ? (
              <DecisionForm key={status} report={report} draft={draft} change={change} onDecided={decided} onCancel={changing && status !== "open" ? leave : undefined} />
            ) : (
              <Decided report={report} onDecided={decided} onChange={() => turn(true)} />
            )}
          </div>
        </div>
      )}
    </li>
  );
}

export function Review() {
  const [list, setList] = useState<ReportStatus>("open");
  const { data, error, mutate } = useReports(list);
  // What was decided here stays in its place until another list is opened, so that the reviewer can go on with it.
  const [kept, setKept] = useState<Report[]>([]);
  const show = (status: ReportStatus) => {
    setList(status);
    setKept([]);
  };
  const decided = (report: Report) => {
    setKept((others) => [...others.filter(({ id }) => id !== report.id), report]);
    void refreshReports();
  };
  const items = data && [...data.items.filter(({ id }) => !kept.some((report) => report.id === id)), ...kept].sort((a, b) => b.id - a.id);
  return (
    <section className="plane" aria-labelledby="reports-title">
      <h2 id="reports-title">What researchers reported</h2>
      <p className={admin.about}>Confirm what is really wrong, and dismiss the rest. The search will be measured with the test cases that come out of it.</p>
      <div className={`choices ${styles.lists}`} role="group" aria-label="Which reports">
        {LISTS.map((status) => (
          <button key={status} type="button" aria-pressed={list === status} onClick={() => show(status)}>{STATUS[status].label}{data && <span className={styles.count}>{data.counts[status]}</span>}</button>
        ))}
      </div>
      <Problem error={error} retry={() => mutate()} />
      {!items && !error && <Loading label="Loading the reports" />}
      {items?.length === 0 && <Empty title={STATUS[list].none}>{STATUS[list].then}</Empty>}
      {items && items.length > 0 && (
        <ul>
          {items.map((report) => <ReportItem key={`${list} ${report.id}`} report={report} list={list} startOpen={items.length === 1} onDecided={decided} />)}
        </ul>
      )}
      {data && data.items.length < data.counts[list] && <p className={`muted ${styles.more}`}>These are the newest {data.items.length} of {data.counts[list]}.</p>}
    </section>
  );
}
