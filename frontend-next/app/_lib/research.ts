// The question being researched and its result. They live in memory only: they outlast a visit to another page, and are
// gone when the tab is closed. Nothing about a question is written to an address, to storage or to a log (rule R5).

import { search, type SearchFilters, type SearchResponse } from "../api";
import { randomId } from "./compat";

export const SCOPES = {
  all: { label: "Everything", filters: {} },
  acts: { label: "Acts", filters: { tiers: ["t0", "t1"] } },
  judgments: { label: "Judgments", filters: { tiers: ["t3", "t4"] } },
  reports: { label: "Reports and handbooks", filters: { tiers: ["t2"] } },
} as const satisfies Record<string, { label: string; filters: SearchFilters }>;

export type Scope = keyof typeof SCOPES;
export type Question = { question: string; scope: Scope; asOf: string | null };

export type ResearchState = {
  form: Question;
  asked: Question | null;
  result: SearchResponse | null;
  error: unknown;
  busy: boolean;
  /** Earlier questions of this visit, newest first. */
  recent: Question[];
};

const START: ResearchState = { form: { question: "", scope: "all", asOf: null }, asked: null, result: null, error: null, busy: false, recent: [] };

let state = START;
let running: AbortController | null = null;
let conversation = "";
const listeners = new Set<() => void>();

const set = (patch: Partial<ResearchState>) => {
  state = { ...state, ...patch };
  listeners.forEach((listener) => listener());
};

const sameQuestion = (a: Question, b: Question) => a.question === b.question && a.scope === b.scope && a.asOf === b.asOf;

export const research = {
  subscribe(listener: () => void) {
    listeners.add(listener);
    return () => void listeners.delete(listener);
  },
  read: () => state,
  readOnServer: () => START,

  edit: (patch: Partial<Question>) => set({ form: { ...state.form, ...patch } }),

  /** `fresh` searches again instead of taking what the service has kept from an earlier search. */
  async ask(patch: Partial<Question> = {}, fresh = false) {
    const form = { ...state.form, ...patch };
    const asked = { ...form, question: form.question.trim() };
    if (!asked.question) return;
    running?.abort();
    const request = new AbortController();
    running = request;
    conversation ||= randomId();
    set({ form, asked, result: null, error: null, busy: true });
    try {
      const filters = { ...SCOPES[asked.scope].filters, ...(asked.asOf ? { as_of: asked.asOf } : {}) } as SearchFilters;
      const result = await search({ query: asked.question, filters, session_id: conversation, ...(fresh ? { fresh } : {}) }, request.signal);
      if (running !== request) return;
      set({ result, busy: false, recent: [asked, ...state.recent.filter((earlier) => !sameQuestion(earlier, asked))].slice(0, 8) });
    } catch (error) {
      if (running === request) set({ error, busy: false });
    }
  },

  /** Leaves the question where it is, to be changed or asked again. */
  stop() {
    running?.abort();
    running = null;
    set({ busy: false, asked: null });
  },

  /** A new conversation: the service forgets what "it" and "that section" referred to. */
  startOver() {
    running?.abort();
    running = null;
    conversation = "";
    set({ ...START, form: { ...START.form, scope: state.form.scope }, recent: state.recent });
  },
};
