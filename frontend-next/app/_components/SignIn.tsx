"use client";

import { type FormEvent, type ReactNode, useId, useRef, useState } from "react";
import { isStatus, type Role } from "../api";
import { useSession, useSignIn } from "../auth";
import { BusyButton, Loading, Problem } from "./basics";
import styles from "./SignIn.module.css";

/** Runs a sign-in and keeps its state; the page notices the new session by itself. */
function useAttempt(onDone?: () => void) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  /** False when it failed. */
  const attempt = async (signIn: () => Promise<void>): Promise<boolean> => {
    setBusy(true);
    setError(null);
    try {
      await signIn();
      onDone?.();
      return true;
    } catch (problem) {
      setError(problem);
      return false;
    } finally {
      setBusy(false);
    }
  };
  return { busy, error, attempt };
}

/** Instead of what the sign-in is for, when it comes in between. */
export const SESSION_ENDED = "Your session has ended. Sign in again and go on: what you wrote is still there.";

/** `children`: what the sign-in is for, where that is not a matter. */
export function ResearcherSignIn({ onDone, children }: { onDone?: () => void; children?: ReactNode }) {
  const { asDemo } = useSignIn();
  const { busy, error, attempt } = useAttempt(onDone);
  return (
    <div className={styles.way}>
      <p>{children ?? "No account and no password. Your matters belong to this browser, so use the same one to find them again."}</p>
      <Problem error={error} />
      <BusyButton className="btn btn-primary" busy={busy} onClick={() => attempt(asDemo)}>Continue as a researcher</BusyButton>
    </div>
  );
}

export function AdminSignIn({ onDone }: { onDone?: () => void }) {
  const { asAdmin } = useSignIn();
  const { busy, error, attempt } = useAttempt(onDone);
  const [password, setPassword] = useState("");
  const [missing, setMissing] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const [field, hint] = [useId(), useId()];
  // Whatever is wrong with the password, the next key goes into its field.
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setMissing(!password);
    if (!password) input.current?.focus();
    else if (!(await attempt(() => asAdmin(password)))) input.current?.select();
  };
  return (
    <form className={styles.way} onSubmit={submit} noValidate>
      <p>For the person who runs the service. The password is the one set as <code className="mono">BL_AUTH__ADMIN_PASSWORD</code> there.</p>
      <div className="field">
        <label htmlFor={field}>Administrator password</label>
        <input
          ref={input} id={field} className="input" type="password" autoComplete="current-password" value={password}
          aria-invalid={missing || isStatus(error, 401)} aria-describedby={missing ? hint : undefined}
          onChange={(event) => { setMissing(false); setPassword(event.target.value); }}
        />
        {missing && <p id={hint} className="field-error">Enter the administrator password.</p>}
      </div>
      <Problem error={error} />
      <BusyButton type="submit" className="btn btn-primary" busy={busy}>Sign in as administrator</BusyButton>
    </form>
  );
}

/** The page takes the place of the sign-in, so the next Tab starts with the page. */
const toPage = () => document.getElementById("main")?.focus({ preventScroll: true });

/** Pages that need a session ask for it in place, and show themselves as soon as it is there. */
export function Gate({ need, title, heading: Heading = "h2", className = "", children }: { need: Role; title: string; heading?: "h1" | "h2"; /** Where the page has no wall of its own around it. */ className?: string; children: ReactNode }) {
  const { session, ready } = useSession();
  if (!ready) return <div className={className}><Loading label="Checking the sign-in" /></div>;
  if (session && (need === "researcher" || session.role === need)) return children;
  return (
    <section className={`${styles.gate} ${className}`} aria-label="Sign in">
      <Heading>{title}</Heading>
      {need === "admin" ? (
        <>
          {session && <p className="muted">You are signed in as {session.name}, who cannot open this page.</p>}
          <AdminSignIn onDone={toPage} />
        </>
      ) : (
        <ResearcherSignIn onDone={toPage} />
      )}
    </section>
  );
}
