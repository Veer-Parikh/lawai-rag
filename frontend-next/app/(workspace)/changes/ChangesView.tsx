"use client";

import { useSearchParams } from "next/navigation";
import { setAddress } from "../../_lib/address";
import { Changes } from "./Changes";
import styles from "./changes.module.css";
import { Versions } from "./Versions";

export function ChangesView() {
  const versions = useSearchParams().get("view") === "versions";
  return (
    <>
      <header className={styles.head}>
        <h1 className="title">What changed officially</h1>
        <p className="lede">
          {versions
            ? "Two versions of one Act, and every section that differs between them."
            : "What the change watch has seen at the official sources. A document that changed is a reason to read it. Whether the law changed is for you to judge."}
        </p>
        <div className="choices" role="group" aria-label="What to show">
          <button type="button" aria-pressed={!versions} onClick={() => setAddress({ view: null })}>Official sources</button>
          <button type="button" aria-pressed={versions} onClick={() => setAddress({ view: "versions" })}>Two versions of one Act</button>
        </div>
      </header>
      <div className="plane">{versions ? <Versions /> : <Changes />}</div>
    </>
  );
}
