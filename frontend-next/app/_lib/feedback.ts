// What a researcher can say about an answer. Problems go to the review queue.

import type { Feedback, FeedbackKind, ProblemKind } from "../api.ts";
import type { Turn } from "./conversation.ts";
import type { Authority } from "./evidence.ts";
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
  return [...told, written?.text ?? ""].filter(Boolean).join("\n\n").slice(0, 12_000);
}

/** The question goes along in any case: the service finds the answer by it, and forgets it unless it is shared (rule R5). */
export function toFeedback({ sent, result, written }: Pick<Turn, "sent" | "result" | "written">, list: readonly Authority[], { kind, comment = "", share = false }: Said): Feedback {
  const model = written?.source === "llm" || written?.source === "cache";
  return {
    query: sent,
    kind,
    comment: comment.trim() || null,
    share_question: share,
    answer: (share && answerOf({ result, written })) || null,
    sources: list.slice(0, 30).map(({ label, item, citation }) => ({ label: label.slice(0, 300), anchor: item?.anchor ?? citation?.anchor ?? null, status: item?.status ?? null })),
    tier: result?.gate.tier ?? null,
    state: written?.state ?? null,
    model: (model && result?.model) || null,
    prompt_version: (model && result?.prompt_version) || null,
    config_hash: result?.config_hash ?? null,
  };
}
