// What a researcher can say about an answer. Problems go to the review queue.

import type { Feedback, FeedbackKind, ProblemKind } from "../api.ts";
import type { Turn } from "./conversation.ts";
import type { Authority } from "./evidence.ts";
import { sameSearch } from "./follow-up.ts";
import { searchedAs } from "./inspect.ts";
import { toldOf } from "./written.ts";

/** In the order in which they do harm. */
export const PROBLEMS: Record<ProblemKind, { label: string; hint: string }> = {
  stale_status: { label: "A status or a date is wrong", hint: "Something is called in force and is not, or the other way round." },
  wrong_source: { label: "A source does not fit", hint: "It does not say what the answer says, or it is about something else." },
  missing_authority: { label: "Something is missing", hint: "A section or a judgment that belongs here." },
  poor_explanation: { label: "The answer is unclear or misses the question", hint: "The sources are right, the words are not." },
};

type Said = { kind: FeedbackKind; comment?: string; /** Whether the reviewers may see the question and the answer. */ share?: boolean };

/** All that was read: what the records say comes before what was written. */
function answerOf({ result, written }: Pick<Turn, "result" | "written">): string {
  const told = result && written?.source !== "records" ? toldOf(result) : [];
  return [...told, written?.text ?? ""].filter(Boolean).join("\n\n");
}

/**
 * The question goes along in any case: the service finds the answer by it, and forgets it unless it is shared (rule R5). A follow-up is shared as the
 * question that it was completed to. It would mean nothing to a reviewer without that, and a test case has nothing before it.
 */
export function toFeedback({ question, sent, result, written }: Pick<Turn, "question" | "sent" | "result" | "written">, list: readonly Authority[], { kind, comment = "", share = false }: Said): Feedback {
  const full = result ? searchedAs(sent, result) : sent;
  const typed = sameSearch(full, question) ? "" : `The question was typed as “${question}”.\n\n`;
  const model = written?.source === "llm" || written?.source === "cache";
  return {
    query: share ? full : sent,
    kind,
    comment: comment.trim() || null,
    share_question: share,
    answer: (share && `${typed}${answerOf({ result, written })}`.trim().slice(0, 12_000)) || null,
    sources: list.slice(0, 30).map(({ label, item, citation, status }) => ({ label: label.slice(0, 300), anchor: item?.anchor ?? citation?.anchor ?? null, status })),
    tier: result?.gate.tier ?? null,
    state: written?.state ?? (result?.answer ? "answered" : null),
    model: (model && result?.model) || null,
    prompt_version: (model && result?.prompt_version) || null,
    config_hash: result?.config_hash ?? null,
  };
}
