import type { ReactNode } from "react";
import { type Op, redlineParagraphs } from "../_lib/diff";
import styles from "./Redline.module.css";

/** Two texts as one: new words in the tint of their law, dropped words struck through. `aside` says which text is which. */
export function Redline({ parts, aside }: { parts: readonly Op[]; aside?: ReactNode }) {
  return (
    <div className={styles.redline}>
      <div className={styles.text}>
        {redlineParagraphs(parts).map((line, index) => (
          <p key={index}>
            {line.map(({ kind, text }, at) => {
              if (kind === "added") return <ins key={at}><mark>{text}</mark> </ins>;
              return kind === "removed" ? <del key={at}>{text} </del> : <span key={at}>{text} </span>;
            })}
          </p>
        ))}
      </div>
      <aside className={styles.key} aria-label="How to read it">
        <p><mark>Tinted</mark> words are new.</p>
        <p><del>Struck</del> words are gone.</p>
        {aside}
      </aside>
    </div>
  );
}
