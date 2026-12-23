"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { readSession, type Session } from "../../api";
import { useSession, useSignIn } from "../../auth";
import { dateAndTime } from "../../_lib/dates";
import { internalPath } from "../../_lib/nav";
import { Loading } from "../../_components/basics";
import { AdminSignIn, ResearcherSignIn } from "../../_components/SignIn";
import styles from "./login.module.css";

const home = (session: Session | null) => (session?.role === "admin" ? "/admin" : "/matters");

export function SignInPage() {
  const router = useRouter();
  const next = internalPath(useSearchParams().get("next"));
  const { session, ready } = useSession();
  const { signOut } = useSignIn();
  if (!ready) return <Loading label="Checking the sign-in" />;
  if (session) {
    return (
      <section className={styles.signedIn} aria-label="Your sign-in">
        <p className="finding tone-ok"><strong>You are signed in as {session.name}</strong></p>
        <p>Until {dateAndTime(new Date(session.expires_at * 1_000).toISOString())}. To use the other way in, sign out first.</p>
        <div className="actions">
          <Link className="btn btn-primary" href={next ?? home(session)}>Continue</Link>
          <button type="button" className="btn" onClick={signOut}>Sign out</button>
        </div>
      </section>
    );
  }
  const go = () => router.replace(next ?? home(readSession()));
  return (
    <div className={styles.ways}>
      <section aria-labelledby="researcher-title">
        <h2 id="researcher-title">Researcher</h2>
        <ResearcherSignIn onDone={go} />
      </section>
      <section aria-labelledby="administrator-title">
        <h2 id="administrator-title">Administrator</h2>
        <AdminSignIn onDone={go} />
      </section>
    </div>
  );
}
