"use client";

import { MagnifyingGlass } from "@phosphor-icons/react/dist/ssr";
import { useRouter } from "next/navigation";
import { useEffect, useRef } from "react";
import { useAsk } from "../_lib/conversation";
import { useCrosswalk } from "../_lib/data";
import { parseSection, sectionHref } from "../_lib/sections";
import { Loading, Problem } from "./basics";
import { SectionOptions, useSectionCombobox } from "./combobox";
import styles from "./Finder.module.css";

const OPEN = "bharat-law:find";

/** The page has one finder; every button that opens it only says so. */
export const openFinder = () => window.dispatchEvent(new Event(OPEN));

const isTyping = (target: EventTarget | null) =>
  target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));

/** Opens a section from any page: "/" or Ctrl+K. Words that name no section become a question. */
export function Finder() {
  const router = useRouter();
  const dialog = useRef<HTMLDialogElement>(null);
  const { data, error, mutate } = useCrosswalk();
  const ask = useAsk();

  const leave = () => dialog.current?.close();
  // The words of a question never go into an address (rule R5), so they are handed over in memory.
  const searchFor = (question: string) => {
    leave();
    ask({ question }, true);
    router.push("/ask");
  };
  const box = useSectionCombobox({
    onChoose: (entry) => {
      leave();
      router.push(sectionHref(entry));
    },
    onOther: searchFor,
  });

  useEffect(() => {
    const open = () => {
      if (!document.querySelector("dialog[open]")) dialog.current?.showModal();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      const shortcut = event.key === "/" ? !event.ctrlKey && !event.metaKey && !event.altKey && !isTyping(event.target) : event.key.toLowerCase() === "k" && (event.ctrlKey || event.metaKey);
      if (!shortcut || document.querySelector("dialog[open]")) return;
      event.preventDefault();
      open();
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener(OPEN, open);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener(OPEN, open);
    };
  }, []);

  const typed = box.draft?.trim() ?? "";
  const words = typed.length > 2 && !parseSection(typed).section;

  return (
    <dialog ref={dialog} className={styles.dialog} aria-label="Find a section" onClose={box.close} onClick={(event) => event.target === event.currentTarget && leave()}>
      <div className={styles.panel}>
        <div className={styles.field}>
          <MagnifyingGlass size={22} aria-hidden="true" />
          {/* The first thing that can take the focus, so the browser puts it here when it opens the dialog. */}
          <input {...box.input} aria-label="Section or words from its heading" placeholder="IPC 302, 65B, dowry death" value={box.draft ?? ""} onChange={(event) => box.edit(event.target.value)} />
          <button type="button" className="link" onClick={leave}>Close</button>
        </div>
        {!data && !error && <Loading label="Loading the sections" />}
        {error && !data && <div className={styles.message}><Problem error={error} retry={() => mutate()} /></div>}
        <SectionOptions box={box} className={styles.options} />
        {words && (
          <button type="button" className={styles.search} onClick={() => searchFor(typed)}>
            <span>Ask “{typed}”</span><span className="muted">in the law and the judgments</span>
          </button>
        )}
        {typed && !words && data && box.options.length === 0 && <p className={styles.message}>No section matches. Try a number with its Act, such as BNS 103.</p>}
        {!typed && <p className={styles.message}>Type a section of the IPC, CrPC, Evidence Act, BNS, BNSS or BSA, or a word from its heading.</p>}
      </div>
    </dialog>
  );
}
