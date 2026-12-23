"use client";

import { type SectionEntry, type SectionRef, refText } from "../_lib/sections";
import { SectionOptions, useSectionCombobox } from "./combobox";
import styles from "./SectionField.module.css";

/** The blank in a headline: "Where is [IPC 302] now?" The highlighter marks the section that the page is about. */
export function SectionField({ value, onChoose }: { value: SectionRef | null; onChoose: (entry: SectionEntry) => void }) {
  const box = useSectionCombobox({ onChoose });
  const text = box.draft ?? (value ? refText(value) : "");
  return (
    <span className={styles.field}>
      <input
        {...box.input}
        className={styles.input}
        aria-label="Section. Type another one to change it"
        placeholder="IPC 302"
        value={text}
        size={Math.max(text.length, 6)}
        onFocus={(event) => event.target.select()}
        onChange={(event) => box.edit(event.target.value)}
        onBlur={box.close}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            box.close();
            event.currentTarget.blur();
          } else box.input.onKeyDown(event);
        }}
      />
      <SectionOptions box={box} className={styles.options} />
    </span>
  );
}
