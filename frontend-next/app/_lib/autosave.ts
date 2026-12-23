import { useCallback, useEffect, useRef, useState } from "react";

const PAUSE = 900;

export type SaveState = "idle" | "changed" | "saving" | "saved" | { error: unknown };

/**
 * Saves a text by itself: a moment after the last key, when the field is left, and when the page is. `value` is what the
 * service has; `save` has to bring it up to date before it ends.
 */
export function useAutosave(value: string, save: (text: string) => Promise<unknown>) {
  const [draft, setDraft] = useState<string | null>(null);
  const [state, setState] = useState<SaveState>("idle");
  const job = useRef<{ draft: string | null; busy: boolean; timer: ReturnType<typeof setTimeout> | undefined }>({ draft: null, busy: false, timer: undefined });
  const latest = useRef(save);
  useEffect(() => { latest.current = save; });

  const flush = useCallback(async () => {
    const work = job.current;
    clearTimeout(work.timer);
    if (work.busy || work.draft === null) return;
    work.busy = true;
    setState("saving");
    try {
      // What is typed while a save is under way is saved right after it.
      while (work.draft !== null) {
        const sent: string = work.draft;
        await latest.current(sent);
        if (work.draft === sent) work.draft = null;
      }
      setDraft(null);
      setState("saved");
    } catch (error) {
      setState({ error });
    } finally {
      work.busy = false;
    }
  }, []);

  const change = useCallback((text: string) => {
    const work = job.current;
    work.draft = text;
    setDraft(text);
    if (!work.busy) setState("changed");
    clearTimeout(work.timer);
    work.timer = setTimeout(flush, PAUSE);
  }, [flush]);

  useEffect(() => {
    const beforeClosing = (event: BeforeUnloadEvent) => {
      if (job.current.draft === null) return;
      void flush();
      event.preventDefault();
    };
    window.addEventListener("beforeunload", beforeClosing);
    return () => {
      window.removeEventListener("beforeunload", beforeClosing);
      void flush();
    };
  }, [flush]);

  return { text: draft ?? value, change, flush, state };
}
