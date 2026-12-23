"use client";

import Link from "next/link";
import { errorText } from "../_lib/data";

/** A mistake in the page itself. Failures of the service are shown where they happen, by <Problem>. */
export default function WorkspaceError({ error, retry }: { error: unknown; retry: () => void }) {
  return (
    <div className="page"><div className="plane">
      <h1 className="title">This page stopped working</h1>
      <p className="lede">The fault is in the page, not in what you did. What you saved in a matter is safe.</p>
      <div className="actions" style={{ marginTop: 28 }}>
        <button type="button" className="btn btn-primary" onClick={() => retry()}>Try again</button>
        <Link className="btn" href="/">Go to the start page</Link>
      </div>
      <details style={{ marginTop: 28 }}>
        <summary>What went wrong, for whoever fixes it</summary>
        <p className="mono" style={{ marginTop: 8 }}>{errorText(error, "The page gave no reason.")}</p>
      </details>
    </div></div>
  );
}
