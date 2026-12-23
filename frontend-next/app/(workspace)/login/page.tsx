import type { Metadata } from "next";
import { Suspense } from "react";
import { Loading } from "../../_components/basics";
import styles from "./login.module.css";
import { SignInPage } from "./SignInPage";

export const metadata: Metadata = { title: "Sign in" };

export default function LoginPage() {
  return (
    <div className="page">
      <header className={styles.head}>
        <h1 className="title">Sign in</h1>
        <p className="lede">Asking, reading and comparing need no sign-in. Keeping results in a matter does.</p>
      </header>
      <Suspense fallback={<div className="plane"><Loading label="Checking the sign-in" /></div>}><SignInPage /></Suspense>
    </div>
  );
}
