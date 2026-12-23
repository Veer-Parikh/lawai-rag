// The conversations of this visit. They live in memory only: they outlast a visit to another page, and are gone when the
// tab is closed. Nothing about a question is written to an address, to storage or to a log (rule R5).

import { useSyncExternalStore } from "react";
import { search, type SearchFilters, type SearchResponse } from "../api";
import { randomId } from "./compat";
import { useHealth } from "./data";
import { longDate } from "./dates";
import { complete } from "./follow-up";

export const SCOPES = {
  all: { label: "Everything", what: "everything", filters: {} },
  acts: { label: "Acts", what: "the Acts", filters: { tiers: ["t0", "t1"] } },
  judgments: { label: "Judgments", what: "judgments", filters: { tiers: ["t3", "t4"] } },
  reports: { label: "Reports", what: "reports and handbooks", filters: { tiers: ["t2"] } },
} as const satisfies Record<string, { label: string; what: string; filters: SearchFilters }>;

export type Scope = keyof typeof SCOPES;
export type Question = { question: string; scope: Scope; asOf: string | null };

/** "Only judgments, law as on 1 January 2020", or nothing when that is how every question starts. */
export const scopeWords = ({ scope, asOf }: Question) => [scope !== "all" && `Only ${SCOPES[scope].what}`, asOf && `Law as on ${longDate(asOf)}`].filter(Boolean).join(", ");

export type Turn = Question & {
  id: string;
  /** What was sent, when the question leaned on the one before and was completed here. */
  sent: string;
  state: "asking" | "answered" | "failed" | "stopped";
  result: SearchResponse | null;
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

const EMPTY: Question = { question: "", scope: "all", asOf: null };
const START: State = { conversations: [], open: null, draft: EMPTY, shown: null };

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

async function send(id: string, turn: Turn, fresh: boolean) {
  const request = new AbortController();
  running.set(turn.id, request);
  try {
    const filters = { ...SCOPES[turn.scope].filters, ...(turn.asOf ? { as_of: turn.asOf } : {}) } as SearchFilters;
    const result = await search({ query: turn.sent, filters, session_id: id, ...(fresh ? { fresh } : {}) }, request.signal);
    update(id, turn.id, { state: "answered", result });
  } catch (error) {
    update(id, turn.id, request.signal.aborted ? { state: "stopped" } : { state: "failed", error });
  }
  running.delete(turn.id);
}

export const talk = {
  edit: (patch: Partial<Question>) => set({ draft: { ...state.draft, ...patch } }),

  /** `completes`: the service has no language model, so questions that lean on the one before are completed here. */
  ask(patch: Partial<Question>, { completes = false, inNew = false } = {}) {
    const draft = { ...state.draft, ...patch };
    const question = draft.question.trim();
    if (!question) return;
    const open = inNew ? null : current();
    if (open?.turns.some((turn) => turn.state === "asking")) return;
    const before = lastUseful(open?.turns ?? []);
    const turn: Turn = { ...draft, question, id: randomId(), sent: (completes && complete(question, before)) || question, state: "asking", result: null, error: null };
    const id = open?.id ?? randomId();
    set({
      conversations: open ? state.conversations : [{ id, turns: [] }, ...state.conversations],
      open: id,
      draft: { ...draft, question: "" },
      shown: { turn: turn.id, source: null },
    });
    change(id, (turns) => [...turns, turn]);
    void send(id, turn, false);
  },

  /** The same question again: after a failure, exactly as typed, elsewhere, or past what the service has kept. */
  again(id: string, patch: Partial<Question & { sent: string }> = {}, fresh = false) {
    const open = current();
    const old = open?.turns.find((turn) => turn.id === id);
    if (!open || !old || running.has(id)) return;
    const turn: Turn = { ...old, ...patch, state: "asking", result: null, error: null };
    update(open.id, id, turn);
    set({ shown: { turn: id, source: null } });
    void send(open.id, turn, fresh);
  },

  stop: () => current()?.turns.forEach((turn) => running.get(turn.id)?.abort()),

  /** A new conversation: "it" and "that section" start over. The others stay in the list. */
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
  return { ...now, conversation, busy: !!conversation?.turns.some((turn) => turn.state === "asking") };
}

/** Asks in the way that this service can take. */
export function useAsk() {
  const { data } = useHealth();
  const completes = data?.dependencies.gemini === "missing";
  return (patch: Partial<Question>, inNew = false) => talk.ask(patch, { completes, inNew });
}
