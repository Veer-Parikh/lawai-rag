// Typed client for the FastAPI service. The types mirror src/bharat_law/api (routers/ and schemas/) and are kept in step
// by hand. Only routes that the service serves are called here; what is missing is listed in _lib/unserved.ts.

import { anySignal, randomId } from "./_lib/compat.ts";
import type { Question } from "./_lib/filters.ts";
import { readEvents } from "./_lib/sse.ts";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");

/** Where Jaeger shows the traces of the service. */
export const JAEGER_URL = (process.env.NEXT_PUBLIC_JAEGER_URL ?? "http://localhost:16686").replace(/\/+$/, "");

const SESSION_KEY = "lawai.session";
const DEVICE_KEY = "lawai.device";
const MINUTE_MS = 60_000;

// ── Session ──────────────────────────────────────────────────────────────────

export type Role = "researcher" | "admin";

export type Session = {
  token: string;
  name: string;
  role: Role;
  /** Seconds since 1970. */
  expires_at: number;
};

const listeners = new Set<() => void>();
let stored: { raw: string | null; session: Session | null } = { raw: null, session: null };
/** Only when the browser refuses storage: the session then lasts as long as the page. Else storage decides, so that signing out in one tab does so in all. */
let unsaved: Session | null = null;

/** The session of this browser. Returns the same object until it changes, so React can subscribe to it. */
export function readSession(): Session | null {
  let raw: string | null = null;
  try {
    raw = window.localStorage.getItem(SESSION_KEY);
  } catch {
    // Storage is unavailable (private mode).
  }
  if (raw !== stored.raw) {
    try {
      stored = { raw, session: raw ? (JSON.parse(raw) as Session) : null };
    } catch {
      stored = { raw, session: null };
    }
  }
  const session = unsaved ?? stored.session;
  return session && session.expires_at * 1000 > Date.now() ? session : null;
}

export function storeSession(session: Session | null) {
  unsaved = null;
  try {
    if (session) window.localStorage.setItem(SESSION_KEY, JSON.stringify(session));
    else window.localStorage.removeItem(SESSION_KEY);
  } catch {
    unsaved = session;
  }
  listeners.forEach((listener) => listener());
}

export function subscribeToSession(listener: () => void) {
  listeners.add(listener);
  window.addEventListener("storage", listener);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", listener);
  };
}

/** A random ID of this browser, so a demo researcher finds their own matters again next time. */
function deviceId(): string | undefined {
  try {
    let id = window.localStorage.getItem(DEVICE_KEY);
    if (!id) {
      id = randomId();
      window.localStorage.setItem(DEVICE_KEY, id);
    }
    return id;
  } catch {
    return undefined;
  }
}

// ── Requests ─────────────────────────────────────────────────────────────────

/** `status` is 0 when no answer came at all. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export const isStatus = (error: unknown, ...statuses: number[]) => error instanceof ApiError && statuses.includes(error.status);

/** An answer that has arrived as a whole. */
type Reply = { status: number; body: string };

/** What went wrong, from any of the service's error bodies: `detail` as text or as a list, or `error` alone. */
function problem({ status, body: text }: Reply): string {
  if (status === 429) {
    // The limit differs from route to route: "Rate limit exceeded: 5 per 1 minute".
    const allowed = /(\d+) per 1 minute/.exec(text)?.[1];
    return `${allowed ? `The service allows ${allowed} requests of this kind a minute, and they are used up.` : "Too many requests at once."} Wait a moment, then try again.`;
  }
  try {
    const body = JSON.parse(text);
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail) && body.detail[0]?.msg) return String(body.detail[0].msg).replace(/^Value error, /, "");
    if (typeof body.error === "string") return body.error;
  } catch {
    // The body is not JSON; the status has to do.
  }
  return `The service answered with an error (${status}).`;
}

/** Aborts when a minute has passed since it began, or since `again` was called. */
function minute() {
  const over = new AbortController();
  const start = () => setTimeout(() => over.abort(), MINUTE_MS);
  let timer = start();
  const end = () => clearTimeout(timer);
  return { signal: over.signal, end, again: () => { end(); timer = start(); } };
}

/** Sends a request. The response that comes back has begun; its body is still to be read, and the connection can break until then. */
async function call(path: string, init: RequestInit, limit: AbortSignal): Promise<Response> {
  const session = readSession();
  const headers = new Headers(init.headers);
  if (session) headers.set("Authorization", `Bearer ${session.token}`);
  if (init.body) headers.set("Content-Type", "application/json");
  const response = await fetch(`${API_URL}${path}`, { ...init, headers, signal: init.signal ? anySignal([init.signal, limit]) : limit });
  if (response.ok) return response;
  const reply = { status: response.status, body: await response.text() };
  // The token has expired, or the service was restarted with another signing secret.
  if (reply.status === 401 && session && !path.startsWith("/auth/admin")) storeSession(null);
  throw new ApiError(reply.status, problem(reply));
}

const UNREACHABLE = `The research service at ${API_URL} cannot be reached. Start the API, then try again.`;
const BROKEN = "The connection broke before the answer was complete, so nothing of it counts. Try again.";

/** What a failed request means to the reader, not to the browser. One that the reader stopped stays what it is. */
function explained(error: unknown, stop: AbortSignal | null | undefined, limit: AbortSignal, lost: string): unknown {
  if (error instanceof ApiError || stop?.aborted) return error;
  return new ApiError(0, limit.aborted ? "The service took longer than a minute to answer. Try again." : lost);
}

async function send(path: string, init: RequestInit = {}): Promise<Reply> {
  const limit = minute();
  try {
    const response = await call(path, init, limit.signal);
    return { status: response.status, body: await response.text() };
  } catch (error) {
    throw explained(error, init.signal, limit.signal, UNREACHABLE);
  } finally {
    limit.end();
  }
}

function parsed<T>(text: string, status: number): T {
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError(status, "The service sent an answer that this page cannot read.");
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const { status, body } = await send(path, init);
  return status === 204 ? (undefined as T) : parsed<T>(body, status);
}

const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) });
const id = encodeURIComponent;

// ── Service state ────────────────────────────────────────────────────────────

export type Health = {
  status: string;
  version: string;
  config_hash: string;
  /** "up", "down", "configured" or "missing" for each of qdrant, redis and gemini. */
  dependencies: Record<string, string>;
};

export const fetchHealth = () => request<Health>("/health");

// ── Sign-in ──────────────────────────────────────────────────────────────────

export const signInDemo = () => request<Session>("/auth/demo", json("POST", { device_id: deviceId() }));
export const signInAdmin = (password: string) => request<Session>("/auth/admin", json("POST", { password }));
export const fetchMe = () => request<Omit<Session, "token">>("/auth/me");

// ── Acts, crosswalk, provisions, timelines ───────────────────────────────────

/** Of a provision on a date, of a document, or the kind of a source that has no such status. */
export type LegalStatus =
  | "in_force"
  | "partly_in_force"
  | "not_in_force"
  | "not_yet_in_force"
  | "repealed"
  | "struck_down"
  | "undated"
  | "superseded"
  | "notified"
  | "enacted"
  | "consolidated_text"
  | "notification"
  | "judgment"
  | "explanatory";

export type ActSummary = {
  code: string;
  title: string;
  act_number: string;
  status: LegalStatus;
  in_force_from: string;
  repealed_on: string | null;
  repealed_by: string | null;
  successor: string | null;
  predecessor: string | null;
  commencement: string | null;
  not_in_force: string[];
  sections_in_catalog: number;
  catalog_built_at: string | null;
};

export type Relation = "equivalent" | "modified" | "omitted" | "new";

export type CrosswalkRow = {
  id: string;
  from_code: string | null;
  from_section: string | null;
  from_heading: string | null;
  to_code: string | null;
  to_section: string | null;
  to_heading: string | null;
  relation: Relation;
  note: string;
  verified: boolean;
  verified_by: string | null;
  verified_at: string | null;
};

export type Crosswalk = { note: string; total: number; verified: number; rows: CrosswalkRow[] };

export type Provision = {
  code: string;
  section: string;
  act_title: string;
  heading: string | null;
  text: string;
  page_anchor: string | null;
  status: LegalStatus;
  status_label: string;
  /** What the official copy says of a section that was repealed before its Act: "Rep. by the A. O. 1937." */
  gone: string | null;
  source_url: string;
  extracted_from: string;
};

export type TimelineEvent = {
  date: string;
  kind: string;
  title: string;
  detail: string;
  code: string | null;
  section: string | null;
  instrument: string | null;
  url: string | null;
  /** The judgment, if the event is a ruling. */
  document_id: string | null;
};

export type Timeline = {
  code: string;
  section: string;
  act_title: string;
  heading: string | null;
  status: LegalStatus;
  status_label: string;
  /** The reasons, in the words that a search uses. */
  status_notes: string[];
  /** What the official copy says of a section that was repealed before its Act: "Rep. by the A. O. 1937." */
  gone: string | null;
  source_url: string;
  text: string | null;
  page_anchor: string | null;
  events: TimelineEvent[];
  related: CrosswalkRow[];
};

export const fetchActs = () => request<ActSummary[]>("/acts");
export const fetchCrosswalk = () => request<Crosswalk>("/crosswalk");
export const fetchProvision = (code: string, section: string) => request<Provision>(`/provisions/${id(code)}/${id(section)}`);

/** `on` is the date that the status is given for, as YYYY-MM-DD; without it, today. */
export const fetchTimeline = (code: string, section: string, on?: string | null) =>
  request<Timeline>(`/timeline/${id(code)}/${id(section)}${on ? `?on=${id(on)}` : ""}`);

export const verifyCrosswalkRow = (rowId: string, verified: boolean, note?: string) =>
  request<CrosswalkRow>(`/admin/crosswalk/${id(rowId)}`, json("PATCH", { verified, ...(note ? { note } : {}) }));

// ── Versions of an Act ───────────────────────────────────────────────────────

export type DocumentSummary = {
  document_id: string;
  title: string;
  act_code: string;
  publisher: string;
  source_url: string;
  status: LegalStatus;
  publication_date: string | null;
  effective_date: string | null;
  source_authority: string;
};

export type DocumentComparison = {
  from_document_id: string;
  to_document_id: string;
  changed_sections: string[];
  added_sections: string[];
  removed_sections: string[];
};

export const fetchDocuments = () => request<DocumentSummary[]>("/documents");
export const compareDocuments = (from: string, to: string) => request<DocumentComparison>(`/documents/${id(from)}/compare/${id(to)}`);

// ── Questions ────────────────────────────────────────────────────────────────

export type SearchFilters = {
  tiers?: string[];
  authorities?: string[];
  doc_types?: string[];
  domains?: string[];
  act_codes?: string[];
  sections?: string[];
  courts?: string[];
  cited_sections?: string[];
  year_from?: number | null;
  year_to?: number | null;
  /** The law as on this date, YYYY-MM-DD. The service refuses dates in the future. */
  as_of?: string | null;
};

export type ChatRequest = {
  query: string;
  filters?: SearchFilters;
  /** Chosen by this client, random and new for each conversation; follow-up questions need it. */
  session_id?: string;
  /** Searches and writes again instead of using what is stored. */
  fresh?: boolean;
};

export type Tier = "HIGH" | "MEDIUM" | "LOW";
export type Route = "fast" | "search" | "clarify" | "refuse";
export type DiffPart = { op: "same" | "added" | "removed"; text: string };

export type Evidence = {
  anchor: string;
  title: string;
  text: string;
  doc_id: string;
  authority: string;
  status: LegalStatus;
  score: number | null;
  tokens: number;
  matched: string[];
  notes: string[];
  relation: string | null;
  successor_of: string | null;
  wording_known: boolean;
  court_note: boolean;
  also_in: string[];
  cited_by: number;
  trimmed: boolean;
  /** Its number in `citations`. */
  citation: number | null;
};

export type Citation = {
  number: number;
  kind: "statute" | "judgment" | "notification" | "explanatory" | "instrument" | "mapping_table";
  label: string;
  text: string;
  anchor: string | null;
  /** Copied word for word from the evidence; "…" stands where it was cut. */
  quote: string;
  page: number | null;
  source: string;
  url: string | null;
  /** The PDF inside the archive at `url`. */
  file: string | null;
  issued_on: string | null;
  retrieved_on: string | null;
  licence: string;
};

export type Candidate = { anchor: string; doc_id: string; score: number; stage: string };

/** What was found for a question, and how it was understood. */
export type SearchResponse = {
  route: Route;
  plan: {
    intent: string;
    decided_by: string;
    text: string;
    provisions: string[];
    acts: string[];
    court: string | null;
    cases: string[];
    domain: string | null;
    as_of: string | null;
    filters: SearchFilters;
    steps: { name: string; detail: string }[];
  };
  /** From our own records, by template. No language model wrote it. */
  answer: { kind: string; statements: { text: string; sources: string[]; citations: number[] }[]; diff: DiffPart[] } | null;
  gate: { tier: Tier; reasons: string[]; top_score: number | null };
  evidence: Evidence[];
  citations: Citation[];
  candidates: Candidate[];
  lists: Record<string, Candidate[]> | null;
  reranked: boolean;
  warnings: string[];
  timings_ms: Record<string, number>;
  cache: { layer: "retrieval" | "semantic"; age_s: number; similarity: number | null } | null;
  /** What was noticed in the question: personal data that was taken out, an instruction to the model, somebody's own case. */
  guardrails: { masked: string[]; injection: string | null; personal: boolean };
  config_hash: string;
  corpus_version: string;
};

/** What was found, and who will write the answer. */
export type ChatFound = SearchResponse & { query_hash: string; model: string; prompt_version: string };

/** How a question ended. The text names its sources as [1], by their numbers in `citations`. */
export type ChatAnswer = {
  /** Withheld: something was written that the sources do not bear out, and it was thrown away. */
  state: "answered" | "abstained" | "clarify" | "refused" | "withheld";
  /** Who wrote it: the language model now or earlier, our own records, or nobody. */
  source: "llm" | "cache" | "records" | "none";
  text: string;
  tier: Tier;
  cited: number[];
  /** What the check of the text found. A severe finding replaced the text. */
  flags: { kind: string; message: string; severe: boolean }[];
  /** The legal status of cited sources that are not simply in force, from the records. */
  notices: string[];
  disclaimer: string;
  /** Of a stored answer. */
  age_s: number | null;
  /** From the question on: "search", "first_token" and "total". */
  timings_ms: Record<string, number>;
};

/** What is kept of a written answer. */
export type Written = Pick<ChatAnswer, "state" | "text" | "cited" | "flags" | "notices" | "disclaimer"> & { model: string };

/** A result as a page shows it, and as a matter keeps it. */
export type Found = Pick<SearchResponse, "route" | "answer" | "gate" | "evidence" | "citations" | "warnings"> & {
  /** What a language model wrote from the sources, or what became of it. Absent when none was asked, and in results saved before there was one. */
  written?: Written;
};

/** Why no answer was written, although the search worked. */
export type ChatFailure = { kind: "quota" | "busy" | "unavailable" | "not_configured" | "incomplete" | "timeout" | "internal"; message: string };

export type ChatEvent =
  | { name: "meta"; data: ChatFound }
  | { name: "token"; data: { text: string } }
  | { name: "final"; data: ChatAnswer }
  | { name: "error"; data: ChatFailure };

/**
 * Asks a question. What was found comes first, then a draft in pieces, and at the end either the checked answer, which replaces the draft, or the reason
 * why there is none. Without such an end it throws. `trace` is the name under which the service records the steps: 32 hexadecimal digits (W3C Trace Context).
 */
export async function* chat(body: ChatRequest, trace: string, signal: AbortSignal): AsyncGenerator<ChatEvent, void, undefined> {
  const limit = minute();
  let begun = false;
  try {
    const response = await call("/chat/stream", { ...json("POST", body), headers: { traceparent: `00-${trace}-${trace.slice(-16)}-01` }, signal }, limit.signal);
    begun = true;
    for await (const { name, data } of readEvents(response.body!)) {
      limit.again();
      yield { name, data: parsed(data, response.status) } as ChatEvent;
      if (name === "final" || name === "error") return;
    }
    throw new ApiError(0, BROKEN);
  } catch (error) {
    throw explained(error, signal, limit.signal, begun ? BROKEN : UNREACHABLE);
  } finally {
    limit.end();
  }
}

/** What each search found on its own. It is a lot, and few want to see it, so it is not a part of the answer. */
export const fetchSearches = async (query: string, filters: SearchFilters) =>
  (await request<SearchResponse>("/search", json("POST", { query, filters, debug: true }))).lists;

// ── Feedback on an answer ────────────────────────────────────────────────────

export type ProblemKind = "wrong_source" | "stale_status" | "missing_authority" | "poor_explanation";
export type FeedbackKind = "helpful" | ProblemKind;

export type SourceShown = { label: string; anchor: string | null; status: string | null };

export type Feedback = {
  /** As it was sent. The service keeps only its hash, unless it is shared. */
  query: string;
  kind: FeedbackKind;
  comment: string | null;
  /** The reviewers may read the question and the answer. */
  share_question: boolean;
  answer: string | null;
  sources: SourceShown[];
  tier: string | null;
  state: string | null;
  model: string | null;
  prompt_version: string | null;
  config_hash: string | null;
};

export const sendFeedback = (body: Feedback) => request<{ recorded: boolean; kind: string; queued_for_review: boolean }>("/feedback", json("POST", body));

/** Open until a reviewer confirms or dismisses it. A confirmed report can be promoted: it becomes a test case, and stays one. */
export type ReportStatus = "open" | "confirmed" | "dismissed" | "promoted";

/** A problem that a researcher reported, as the reviewers see it. */
export type Report = Omit<Feedback, "query" | "kind" | "share_question"> & {
  id: number;
  created_at: string;
  kind: ProblemKind;
  query_hash: string;
  /** This and the answer are null unless they were shared. */
  question: string | null;
  status: ReportStatus;
  reviewer_note: string | null;
  /** What a search for the question should find. */
  expected_anchors: string[];
  /** There must be no answer to the question. */
  must_abstain: boolean;
  resolved_by: string | null;
  resolved_at: string | null;
  case_id: string | null;
};

/** What is left out stays as it was. */
export type Decision = { status: Exclude<ReportStatus, "promoted">; reviewer_note: string; expected_anchors?: string[]; must_abstain?: boolean };

/** The most that the service gives at once, newest first. */
const REPORTS = 500;

export const fetchReports = (status: ReportStatus) => request<{ counts: Record<ReportStatus, number>; items: Report[] }>(`/admin/review?status=${status}&limit=${REPORTS}`);
export const decideReport = (reportId: number, decision: Decision) => request<Report>(`/admin/review/${reportId}`, json("PATCH", decision));
export const makeTestCase = (reportId: number) => request<{ case: { id: string } }>(`/admin/review/${reportId}/promote`, { method: "POST" });

// ── Judgments ────────────────────────────────────────────────────────────────

export type JudgmentPassage = {
  /** After the name of the judgment: "p12", or "pg3" for a page without a numbered paragraph yet. */
  anchor: string;
  paragraph: number | null;
  /** Of the PDF. */
  page: number;
  /** Written by the editors of the law report, not by the court. */
  headnote: boolean;
  /** With the lines of the PDF. */
  text: string;
};

export type Judgment = {
  doc_id: string;
  title: string;
  court: string | null;
  citation: string | null;
  case_id: string | null;
  decided_on: string | null;
  judge: string | null;
  cited_sections: string[];
  source: string;
  url: string;
  /** The PDF inside the archive at `url`. */
  file: string | null;
  licence: string;
  retrieved_on: string;
  passages: JudgmentPassage[];
  /** It is from the law report, and where the summary of its editors ends was not recognised. */
  unmarked_headnote: boolean;
};

export const fetchJudgment = (docId: string) => request<Judgment>(`/judgments/${id(docId)}`);

// ── Changes ──────────────────────────────────────────────────────────────────

export type ChangeEvent = {
  id: number;
  source_id: string;
  title: string;
  url: string | null;
  authority: string | null;
  outcome: "new" | "changed" | "unchanged" | "failed" | "added";
  checked_at: string;
  content_hash: string | null;
  previous_hash: string | null;
  error: string | null;
  detail: string | null;
};

export const fetchChanges = (limit = 200) => request<{ events: ChangeEvent[] }>(`/changes?limit=${limit}`);

// ── Matters ──────────────────────────────────────────────────────────────────

/** What is kept with a saved question. The memo export reads every field but `found`. */
export type SavedAnswer = {
  answer: string;
  confidence_tier: Tier;
  citations: { text: string; verified: boolean; source_urls: string[] }[];
  sources: {
    act_name?: string | null;
    case_name?: string | null;
    source_file?: string | null;
    section?: string | null;
    legal_status?: string | null;
    effective_date?: string | null;
    source_url?: string | null;
  }[];
  citation_warnings: string[];
  /** The result as it was when it was saved, for showing it again. Entries of the old workspace do not have it. */
  found?: Found & {
    /** Where it was searched, if not everywhere. */
    asked?: Pick<Question, "scope" | "narrow">;
  };
};

export type MatterEntry = {
  id: string;
  matter_id: string;
  created_at: string;
  question: string;
  as_of: string | null;
  answer: SavedAnswer;
  note: string;
};

export type Matter = {
  id: string;
  title: string;
  reference: string;
  notes: string;
  created_at: string;
  updated_at: string;
  entry_count: number;
  entries: MatterEntry[];
};

const matterPath = (matterId: string, entryId?: string) => `/matters/${id(matterId)}${entryId ? `/entries/${id(entryId)}` : ""}`;

export const fetchMatters = () => request<Matter[]>("/matters");
export const fetchMatter = (matterId: string) => request<Matter>(matterPath(matterId));
export const createMatter = (body: { title: string; reference?: string; notes?: string }) => request<Matter>("/matters", json("POST", body));
export const updateMatter = (matterId: string, body: { title?: string; reference?: string; notes?: string }) =>
  request<Matter>(matterPath(matterId), json("PATCH", body));
export const deleteMatter = (matterId: string) => request<void>(matterPath(matterId), { method: "DELETE" });
export const saveEntry = (matterId: string, body: { question: string; as_of: string | null; answer: SavedAnswer; note: string }) =>
  request<MatterEntry>(`${matterPath(matterId)}/entries`, json("POST", body));
export const updateEntryNote = (matterId: string, entryId: string, note: string) =>
  request<MatterEntry>(matterPath(matterId, entryId), json("PATCH", { note }));
export const deleteEntry = (matterId: string, entryId: string) => request<void>(matterPath(matterId, entryId), { method: "DELETE" });
export const fetchMemo = async (matterId: string) => (await send(`${matterPath(matterId)}/memo.md`)).body;

// ── Administration ───────────────────────────────────────────────────────────

export type Job<Result = unknown> = {
  job_id: string;
  kind: string;
  status: "running" | "completed" | "failed";
  requested_by: string;
  started_at: string;
  finished_at: string | null;
  progress_done: number;
  progress_total: number;
  current: string;
  result: Result | null;
  error: string | null;
};

export type CatalogResult = { code: string; status: "built" | "skipped" | "failed"; sections: number; reason: string | null };

export const fetchCatalogBuild = () => request<{ job: Job<CatalogResult[]> | null }>("/admin/catalog/build");
export const startCatalogBuild = () => request<Job<CatalogResult[]>>("/admin/catalog/build", json("POST", { codes: null }));

export type CacheLayer = {
  layer: string;
  /** Off when a setting of the service switches it off. */
  on: boolean;
  hits: number;
  misses: number;
  errors: number;
  not_stored: number;
  mean_hit_ms: number | null;
};

/** The counters start at zero with the service. */
export type CacheFigures = { since: string; ttl_s: number; vector_ttl_s: number; layers: CacheLayer[] };

export const fetchCacheFigures = () => request<CacheFigures>("/admin/cache");

export type WatchedSource = {
  source_id: string;
  title: string;
  url: string;
  authority: string;
  document_type: string;
  last_check: ChangeEvent | null;
  last_change: ChangeEvent | null;
};

export type SourcesOverview = {
  sources: WatchedSource[];
  not_watched: { source_id: string; title: string; authority: string | null; reason: string }[];
  /** 0 when the service does not check by itself. */
  interval_hours: number;
  job: Job<Record<string, number>> | null;
};

export const fetchSources = () => request<SourcesOverview>("/admin/sources");
export const startSourceCheck = (sourceIds?: string[]) =>
  request<Job<Record<string, number>>>("/admin/sources/check", json("POST", { source_ids: sourceIds ?? null }));
