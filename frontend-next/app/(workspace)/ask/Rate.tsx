"use client";

import { type FormEvent, useId, useState } from "react";
import { type ProblemKind, sendFeedback } from "../../api";
import { useSession } from "../../auth";
import type { Turn } from "../../_lib/conversation";
import { errorText } from "../../_lib/data";
import type { Authority } from "../../_lib/evidence";
import { PROBLEMS, toFeedback } from "../../_lib/feedback";
import { say } from "../../_lib/say";
import { forgetUnsent, hasUnsent, useUnsent } from "../../_lib/unsent";
import { BusyButton, Loading, Problem } from "../../_components/basics";
import { Dialog, FIRST } from "../../_components/Dialog";
import { ResearcherSignIn, SESSION_ENDED } from "../../_components/SignIn";
import styles from "./forms.module.css";

type Props = { turn: Turn; list: readonly Authority[] };
const KINDS = Object.keys(PROBLEMS) as ProblemKind[];

const wordsOf = ({ id }: Turn) => `report ${id}`;

function Report({ turn, list, onSent, onCancel }: Props & { onSent: () => void; onCancel: () => void }) {
  const [{ kind, comment, share }, change] = useUnsent(wordsOf(turn), () => ({ kind: null as ProblemKind | null, comment: "", share: false }));
  const [missing, setMissing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [firstId, missingId, commentId] = [useId(), useId(), useId()];

  const send = async (event: FormEvent) => {
    event.preventDefault();
    if (!kind) {
      setMissing(true);
      document.getElementById(firstId)?.focus();
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await sendFeedback(toFeedback(turn, list, { kind, comment, share }));
      onSent();
    } catch (problem) {
      setError(problem);
      setBusy(false);
    }
  };

  return (
    <form className={styles.form} onSubmit={send} noValidate>
      <fieldset className={styles.options} data-whole aria-describedby={missing ? missingId : undefined}>
        <legend>What is wrong?</legend>
        {KINDS.map((key, index) => (
          <label key={key}>
            <input
              type="radio" name="kind" checked={kind === key} onChange={() => { change({ kind: key }); setMissing(false); }}
              {...(index === 0 && { id: firstId, ...FIRST })}
            />
            <span><strong>{PROBLEMS[key].label}</strong><small>{PROBLEMS[key].hint}</small></span>
          </label>
        ))}
      </fieldset>
      {missing && <p id={missingId} className="field-error">Choose what is wrong.</p>}
      <div className="field">
        <label htmlFor={commentId}>What should it be? <span className="muted">(optional)</span></label>
        <textarea id={commentId} className="input" rows={3} maxLength={500} value={comment} onChange={(event) => change({ comment: event.target.value })} />
      </div>
      <label className={styles.check}>
        <input type="checkbox" checked={share} onChange={(event) => change({ share: event.target.checked })} />
        <span>Let the reviewers read the question and the answer<small>Phone numbers and the like are taken out. Otherwise they see the sources and your words here, but not what you asked.</small></span>
      </label>
      <Problem error={error} />
      <div className="actions">
        <BusyButton type="submit" className="btn btn-primary" busy={busy}>Send the report</BusyButton>
        <button type="button" className="btn" onClick={onCancel}>Cancel</button>
      </div>
    </form>
  );
}

const WHY_SIGN_IN = "Feedback is taken from people who are signed in. That needs no account and no password.";

/** Two words of praise, or a report for the review queue. Both need a sign-in, which happens in place. */
export function Rate({ turn, list }: Props) {
  const { session } = useSession();
  const [open, setOpen] = useState<"helped" | "report" | null>(null);
  const [helped, setHelped] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [sent, setSent] = useState(false);
  const close = () => {
    forgetUnsent(wordsOf(turn));
    setOpen(null);
    setSent(false);
    setError(null);
  };

  const praise = async () => {
    if (helped) return;
    setBusy(true);
    setError(null);
    try {
      await sendFeedback(toFeedback(turn, list, { kind: "helpful" }));
      setHelped(true);
      setOpen(null);
    } catch (problem) {
      if (open) setError(problem);
      else say(`That was not sent. ${errorText(problem)}`);
    }
    setBusy(false);
  };

  return (
    <>
      <span className="actions">
        <BusyButton className="link" spinner={false} busy={busy} aria-disabled={busy || helped || undefined} onClick={() => (session ? praise() : setOpen("helped"))}>
          <span aria-live="polite">{helped ? "Thank you" : "It helped"}</span>
        </BusyButton>
        <button type="button" className="link" onClick={() => setOpen("report")}>Report a problem</button>
      </span>
      <Dialog title={sent ? "Thank you" : open === "helped" ? "Say that it helped" : "Report a problem"} open={open !== null} onClose={close}>
        {open === "helped" ? (
          session && !error ? <Loading label="Sending" /> : (
            <>
              <Problem error={error} retry={praise} />
              {!session && <ResearcherSignIn onDone={praise}>{WHY_SIGN_IN}</ResearcherSignIn>}
            </>
          )
        ) : !session ? (
          <ResearcherSignIn>{hasUnsent(wordsOf(turn)) ? SESSION_ENDED : WHY_SIGN_IN}</ResearcherSignIn>
        ) : sent ? (
          <>
            <p role="status">The report is in the review queue. The answer stays as it is until somebody has looked at it.</p>
            <div className="actions"><button type="button" className="btn btn-primary" onClick={close} {...FIRST}>Close</button></div>
          </>
        ) : (
          <Report turn={turn} list={list} onSent={() => setSent(true)} onCancel={close} />
        )}
      </Dialog>
    </>
  );
}
