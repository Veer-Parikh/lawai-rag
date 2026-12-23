"use client";

import { type KeyboardEvent, useEffect, useId, useMemo, useRef, useState } from "react";
import { ACT, domainOf } from "../_lib/acts";
import { useCrosswalk, useSectionIndex } from "../_lib/data";
import { counterparts, listSections, parseSection, refText, type SectionEntry, suggest } from "../_lib/sections";
import styles from "./combobox.module.css";

/** What was typed, the sections that match it, and the keyboard behaviour of a combobox over them. */
export function useSectionCombobox({ onChoose, onOther, limit = 8 }: { onChoose: (entry: SectionEntry) => void; onOther?: (text: string) => void; limit?: number }) {
  const id = useId();
  const index = useSectionIndex();
  const [draft, setDraft] = useState<string | null>(null);
  const [active, setActive] = useState(0);

  const options = useMemo(() => {
    if (!draft?.trim()) return [];
    const found = suggest(index, draft, limit);
    const { code, section } = parseSection(draft);
    // The crosswalk does not name every section of the old Acts, so one that is typed in full can be opened all the same.
    if (code && section && !found.some((entry) => entry.section === section)) return [{ code, section, heading: "" }, ...found].slice(0, limit);
    return found;
  }, [index, draft, limit]);

  const optionId = (position: number) => `${id}-${position}`;
  const edit = (text: string) => {
    setDraft(text);
    setActive(0);
  };
  const close = () => setDraft(null);
  const choose = (entry: SectionEntry) => {
    close();
    onChoose(entry);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return;
    if ((event.key === "ArrowDown" || event.key === "ArrowUp") && options.length > 0) {
      event.preventDefault();
      setActive((active + (event.key === "ArrowDown" ? 1 : options.length - 1)) % options.length);
    } else if (event.key === "Enter") {
      event.preventDefault();
      if (options[active]) choose(options[active]);
      else if (draft?.trim()) onOther?.(draft.trim());
    }
  };

  return {
    draft,
    options,
    active,
    edit,
    close,
    choose,
    listId: `${id}-list`,
    optionId,
    setActive,
    input: {
      role: "combobox",
      "aria-autocomplete": "list",
      "aria-expanded": options.length > 0,
      "aria-controls": `${id}-list`,
      "aria-activedescendant": options.length > 0 ? optionId(active) : undefined,
      autoComplete: "off",
      autoCapitalize: "characters",
      spellCheck: false,
      onKeyDown,
    } as const,
  };
}

type Combobox = ReturnType<typeof useSectionCombobox>;

/** Spans, because the list also opens inside a headline, where only text-level elements are allowed. */
export function SectionOptions({ box, className = "" }: { box: Combobox; className?: string }) {
  const { data } = useCrosswalk();
  const list = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    list.current?.children[box.active]?.scrollIntoView({ block: "nearest" });
  }, [box.active]);

  return (
    <span ref={list} id={box.listId} role="listbox" aria-label="Sections" className={`${styles.list} ${className}`} hidden={box.options.length === 0}>
      {box.options.map((entry, position) => {
        const other = data ? counterparts(data.rows, entry) : null;
        return (
          <span
            key={refText(entry)}
            id={box.optionId(position)}
            role="option"
            aria-selected={position === box.active}
            className={styles.option}
            data-domain={domainOf(entry.code)}
            onPointerMove={() => box.active !== position && box.setActive(position)}
            onPointerDown={(event) => event.preventDefault()} // keeps the focus in the field
            onClick={() => box.choose(entry)}
          >
            <span className={styles.ref}>{refText(entry)}</span>
            <span className={styles.heading}>{entry.heading || "Not named in the crosswalk"}</span>
            <span className={styles.other}>
              {other?.alone && (other.era === "old" ? "not carried over" : "new")}
              {other && !other.alone && `${other.era === "old" ? "now" : "was"} ${ACT[entry.code].other} ${listSections(other.sections.map((ref) => ref.section), 2)}`}
            </span>
          </span>
        );
      })}
    </span>
  );
}
