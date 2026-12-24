import { useCallback, useEffect, useState } from "react";

const PAUSE = 900;

export type SaveState = "idle" | "changed" | "saving" | "saved" | { error: unknown };

/** Texts that could not be saved before their page was left, by the ID of their note. In memory only (rule R5). */
const kept = new Map<string, { draft: string; error: unknown }>();

type Parts = {
  send: (text: string) => Promise<unknown>;
  /** `draft` is what the reader typed and the service does not have yet. */
  show: (draft: string | null, state: SaveState) => void;
  /** The page is gone, and its text could not be saved. */
  lost: (error: unknown) => void;
};

/** Saves one text: never twice at the same time, and never without a word when it fails. */
export function createSaver(id: string) {
  let parts: Parts = { send: async () => {}, show: () => {}, lost: () => {} };
  let draft = kept.get(id)?.draft ?? null;
  let busy = false;
  let left = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const flush = async () => {
    clearTimeout(timer);
    if (busy || draft === null) return;
    busy = true;
    parts.show(draft, "saving");
    try {
      // What is typed while a save is under way is saved right after it.
      while (draft !== null) {
        const sent: string = draft;
        await parts.send(sent);
        if (draft === sent) draft = null;
      }
      kept.delete(id);
      parts.show(null, "saved");
    } catch (error) {
      if (left && draft !== null) {
        kept.set(id, { draft, error });
        parts.lost(error);
      }
      parts.show(draft, { error });
    } finally {
      busy = false;
    }
  };

  return {
    /** What it works with, which changes as the page does. */
    use(now: Parts) {
      parts = now;
    },
    flush,
    pending: () => draft !== null,
    /** What the field shows first: a text that is still waiting from the last visit, or what the service has. */
    start: (): { draft: string | null; state: SaveState } => {
      const waiting = kept.get(id);
      return waiting ? { draft: waiting.draft, state: { error: waiting.error } } : { draft: null, state: "idle" };
    },
    type(text: string) {
      draft = text;
      parts.show(text, busy ? "saving" : "changed");
      clearTimeout(timer);
      timer = setTimeout(flush, PAUSE);
    },
    open() {
      left = false;
    },
    leave() {
      left = true;
      return flush();
    },
  };
}

/**
 * Saves a text by itself: a moment after the last key, when the field is left, and when the page is. `value` is what the
 * service has; `save` has to bring it up to date before it ends. `lost` is told when that fails after the page was left:
 * the text then waits here until its field is opened again.
 */
export function useAutosave(id: string, value: string, save: (text: string) => Promise<unknown>, lost: (error: unknown) => void) {
  const [saver] = useState(() => createSaver(id));
  const [{ draft, state }, setShown] = useState(saver.start);
  useEffect(() => saver.use({ send: save, show: (draft, state) => setShown({ draft, state }), lost }));
  const change = useCallback((text: string) => saver.type(text), [saver]);

  useEffect(() => {
    saver.open();
    const beforeClosing = (event: BeforeUnloadEvent) => {
      if (!saver.pending()) return;
      void saver.flush();
      event.preventDefault();
    };
    window.addEventListener("beforeunload", beforeClosing);
    return () => {
      window.removeEventListener("beforeunload", beforeClosing);
      void saver.leave();
    };
  }, [saver]);

  return { text: draft ?? value, change, flush: saver.flush, state };
}
