// The conversations of this visit. They live in memory only: they outlast a visit to another page, and are gone when the
// tab is closed. Nothing about a question is written to an address, to storage or to a log (rule R5).

import { useSyncExternalStore } from "react";
import { chat, type ChatAnswer, type ChatFailure, type ChatFound } from "../api";
import { randomId } from "./compat";
import { useHealth } from "./data";
import { keepFor, PLAIN, type Question, scopeWords, toFilters } from "./filters";
import { complete } from "./follow-up";
import { searchedAs } from "./inspect";

export type Turn = Question & {
  id: string;
  /** What was sent. It is not what was typed when the question leaned on the one before, and was completed here or asked again in full. */
  sent: string;
  /** The name of its trace in Jaeger; a new one each time it is asked. */
  trace: string;
  /** Writing: the sources are there, the answer is not. */
  state: "asking" | "writing" | "answered" | "failed" | "stopped";
  result: ChatFound | null;
  /** How it ended. */
  written: ChatAnswer | null;
  /** Why nothing was written, although the search worked. */
  unwritten: ChatFailure | null;
  error: unknown;
};

/** `id` is also the session that the service keeps the earlier questions of. */
export type Conversation = { id: string; turns: Turn[] };

type State = {
  conversations: Conversation[];
  /** Null while a new one has no question yet. */
  open: string | null;
  draft: Question;
  /** The turn whose sources are shown, and the source that was pointed at. */
  shown: { turn: string; source: number | null } | null;
};

const EMPTY: Question = { question: "", ...PLAIN };
const START: State = { conversations: [], open: null, draft: EMPTY, shown: null };

const BLANK = { result: null, written: null, unwritten: null, error: null } satisfies Partial<Turn>;

let state = START;
const running = new Map<string, AbortController>();
const listeners = new Set<() => void>();

const set = (patch: Partial<State>) => {
  state = { ...state, ...patch };
  listeners.forEach((listener) => listener());
};
const change = (id: string, turns: (turns: Turn[]) => Turn[]) =>
  set({ conversations: state.conversations.map((item) => (item.id === id ? { ...item, turns: turns(item.turns) } : item)) });
const update = (id: string, turn: string, patch: Partial<Turn>) => change(id, (turns) => turns.map((item) => (item.id === turn ? { ...item, ...patch } : item)));

/** What "it" can stand for in the next question: the last result that was about something. */
export const lastUseful = (turns: readonly Turn[]) => turns.findLast(({ result }) => result && result.route !== "refuse" && result.route !== "clarify")?.result ?? null;

const current = () => state.conversations.find(({ id }) => id === state.open) ?? null;
const isBusy = (turn: Turn) => turn.state === "asking" || turn.state === "writing";

// ── The words of an answer that is still being written ───────────────────────

// They change many times a second, so they are kept apart: only the one place that shows them is drawn again.
const drafts = new Map<string, string>();
const readers = new Set<() => void>();
const write = (turn: string, text: string | null) => {
  if (text === null) drafts.delete(turn);
  else drafts.set(turn, (drafts.get(turn) ?? "") + text);
  readers.forEach((reader) => reader());
};
const read = (reader: () => void) => {
  readers.add(reader);
  return () => void readers.delete(reader);
};

/** Nobody has checked it yet, and it is gone as soon as the answer is there. */
export const useDraft = (turn: string) => useSyncExternalStore(read, () => drafts.get(turn) ?? "", () => "");

async function send(id: string, turn: Turn, { fresh = false, last = true } = {}) {
  const request = new AbortController();
  running.set(turn.id, request);
  try {
    const question = { query: turn.sent, filters: toFilters(turn), ...(last && { session_id: id }), ...(fresh && { fresh }) };
    for await (const { name, data } of chat(question, turn.trace, request.signal)) {
      if (name === "meta") update(id, turn.id, { state: "writing", result: data });
      else if (name === "token") write(turn.id, data.text);
      else update(id, turn.id, { state: "answered", ...(name === "final" ? { written: data } : { unwritten: data }) });
    }
  } catch (error) {
    update(id, turn.id, request.signal.aborted ? { state: "stopped" } : { state: "failed", error });
  }
  running.delete(turn.id);
  write(turn.id, null);
}

export const talk = {
  edit(patch: Partial<Question>) {
    const draft = { ...state.draft, ...patch };
    set({ draft: { ...draft, narrow: keepFor(draft.scope, draft.narrow) } });
  },

  /** `completes`: see `useCompletes`. */
  ask(patch: Partial<Question>, { completes = false, inNew = false } = {}) {
    const draft = { ...state.draft, ...patch };
    const question = draft.question.trim();
    if (!question) return;
    const open = inNew ? null : current();
    if (open?.turns.some(isBusy)) return;
    const before = lastUseful(open?.turns ?? []);
    const turn: Turn = { ...draft, question, id: randomId(), sent: (completes && complete(question, before)) || question, trace: randomId(), state: "asking", ...BLANK };
    const id = open?.id ?? randomId();
    set({
      conversations: open ? state.conversations : [{ id, turns: [] }, ...state.conversations],
      open: id,
      draft: { ...draft, question: "" },
      shown: { turn: turn.id, source: null },
    });
    change(id, (turns) => [...turns, turn]);
    void send(id, turn);
  },

  /**
   * The same question again: after a failure, exactly as typed, elsewhere, or past what the service has kept. The service completes a question from the last
   * ones of the conversation, and by now others can have followed: so this one is sent in full, and only the last one becomes what the next question leans on.
   */
  again(id: string, patch: Partial<Question & { sent: string }> = {}, fresh = false) {
    const open = current();
    const old = open?.turns.find((turn) => turn.id === id);
    if (!open || !old || running.has(id)) return;
    const sent = old.result ? searchedAs(old.sent, old.result) : old.sent;
    const turn: Turn = { ...old, sent, ...patch, trace: randomId(), state: "asking", ...BLANK };
    update(open.id, id, turn);
    // A filter that was taken off this question stays off for the next one, unless others were chosen since.
    const draft = scopeWords(state.draft) === scopeWords(old) ? { ...state.draft, scope: turn.scope, narrow: turn.narrow } : state.draft;
    set({ shown: { turn: id, source: null }, draft });
    void send(open.id, turn, { fresh, last: open.turns.at(-1)?.id === id });
  },

  stop: () => current()?.turns.forEach((turn) => running.get(turn.id)?.abort()),

  /** A new conversation: "it" and "that section" start over, and so do the limits. The others stay in the list. */
  begin: () => set({ open: null, draft: { ...EMPTY, scope: state.draft.scope }, shown: null }),
  show(id: string) {
    const last = state.conversations.find((item) => item.id === id)?.turns.at(-1);
    set({ open: id, shown: last ? { turn: last.id, source: null } : null, draft: { ...state.draft, question: "" } });
  },
  forget(id: string) {
    state.conversations.find((item) => item.id === id)?.turns.forEach((turn) => running.get(turn.id)?.abort());
    set({ conversations: state.conversations.filter((item) => item.id !== id), ...(state.open === id ? { open: null, shown: null } : {}) });
  },
  point: (turn: string, source: number | null) => set({ shown: { turn, source } }),
};

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => void listeners.delete(listener);
};

export function useTalk() {
  const now = useSyncExternalStore(subscribe, () => state, () => START);
  const conversation = now.conversations.find(({ id }) => id === now.open) ?? null;
  return { ...now, conversation, busy: !!conversation?.turns.some(isBusy) };
}

/** Without a language model, the service takes every question as it is typed, and those that lean on the one before are completed here. */
export const useCompletes = () => useHealth().data?.dependencies.gemini === "missing";

/** Asks in the way that this service can take. */
export function useAsk() {
  const completes = useCompletes();
  return (patch: Partial<Question>, inNew = false) => talk.ask(patch, { completes, inNew });
}
