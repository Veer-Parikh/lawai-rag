// A conversation needs questions that lean on the one before: "What replaced it?" The service completes them with its
// language model. Where that is not configured, this does the plain cases, and the page shows what the question became.

import type { SearchResponse } from "../api.ts";
import { ACT } from "./acts.ts";
import { sectionOf } from "./evidence.ts";
import { parseSection, refText, sameSection, type SectionRef } from "./sections.ts";

type Result = Pick<SearchResponse, "plan" | "answer" | "evidence" | "gate">;

/** What was found, unless it was not enough to answer from: then nothing goes on from it either (rule R3). */
const foundIn = ({ evidence, gate }: Pick<Result, "evidence" | "gate">) => (gate.tier === "LOW" ? [] : unique(evidence.map(({ anchor }) => sectionOf(anchor))));

/** "section 302 IPC", "section 65B of the Evidence Act" */
export const inWords = ({ code, section }: SectionRef) => `section ${section} ${ACT[code].spoken === code ? code : `of the ${ACT[code].spoken}`}`;

function unique(refs: (SectionRef | null)[]): SectionRef[] {
  const list: SectionRef[] = [];
  for (const ref of refs) if (ref && !list.some((other) => sameSection(other, ref))) list.push(ref);
  return list;
}

/** What "it" is, and what "them" are, after this result. Empty when that is open: then nothing is completed. */
export function subjectsOf({ plan, answer, evidence }: Result): { it: SectionRef | null; them: SectionRef[] } {
  const named = unique(plan.provisions.map(sectionOf));
  const shown = answer ? unique(evidence.map(({ anchor }) => sectionOf(anchor))) : [];
  return { it: named.length === 1 ? named[0] : null, them: named.length === 2 ? named : named.length < 2 && shown.length === 2 ? shown : [] };
}

const ONE = /\b(?:it|(?:this|that|the|said) (?:section|provision))\b/i;
const ITS = /\bits ((?:[\w-]+ ){0,2}[\w-]+)(?=\s*(?:[?.!,;]|$))/i;
const TWO = /\b(?:them|they|both(?: of them)?|(?:the|these|those) (?:two|sections)|the two sections)\b/i;
/** "Is it a crime to …", "Is it true that …": here "it" stands for nothing. */
const EMPTY_IT = /\bit(?:'s| is| was)?\b[^?]*\b(?:to|that|if|when|whether)\b/i;
const LONGEST = 12;

/** Whether a question is short and names no section, so that it may lean on the one before. */
function leans(question: string): boolean {
  const { code, section } = parseSection(question);
  return !code && !section && question.trim().split(/\s+/).length <= LONGEST;
}

function about(question: string, it: SectionRef): string | null {
  if (ITS.test(question)) return question.replace(ITS, (_, what: string) => `the ${what} of ${inWords(it)}`);
  if (ONE.test(question) && !EMPTY_IT.test(question)) return question.replace(ONE, inWords(it));
  return null;
}

/** The question with its section named, or null when nothing in it leans on the one before. */
export function complete(question: string, before: Result | null | undefined): string | null {
  if (!before || !leans(question)) return null;
  const { it, them } = subjectsOf(before);
  if (them.length === 2 && TWO.test(question)) return question.replace(TWO, them.map(inWords).join(" and "));
  return it && about(question, it);
}

/** What a question can have meant when "it" could be any of several sections. The reader picks one; nothing is guessed. */
export function readings(question: string, before: Result | null | undefined, limit = 3): string[] {
  if (!before || !leans(question)) return [];
  const sections = unique([...before.plan.provisions.map(sectionOf), ...foundIn(before)]);
  return sections.slice(0, limit).flatMap((ref) => about(question, ref) ?? []);
}

const bare = (question: string) => question.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();

/** Whether two wordings differ in nothing but case and punctuation. */
export const sameSearch = (a: string, b: string) => bare(a) === bare(b);

/** Questions that go on from a result. Each one names its section, so that it can stand alone. */
export function nextQuestions(result: Result, asked: readonly string[], limit = 3): string[] {
  const { plan } = result;
  const { it, them } = subjectsOf(result);
  const statutes = foundIn(result);
  const of = it ?? them[0] ?? statutes[0];
  if (!of) return [];
  const [old, fresh] = (["old", "new"] as const).map((era) => (ACT[of.code].era === era ? of : statutes.find((ref) => ref.code === ACT[of.code].other)));
  const list: string[] = [];
  if (!it && them.length === 0) list.push(`What does ${inWords(of)} say?`);
  if (old && fresh) {
    if (plan.intent !== "compare") list.push(`What changed between ${refText(old)} and ${refText(fresh)}?`);
    if (plan.intent !== "temporal_status") list.push(`Is ${inWords(fresh)} in force?`);
  } else if (plan.intent !== "crosswalk") {
    list.push(ACT[of.code].era === "old" ? `Which ${ACT[of.code].other} section replaced ${inWords(of)}?` : `Which ${ACT[ACT[of.code].other].spoken} section did ${inWords(of)} replace?`);
  }
  if (plan.intent !== "case_law") list.push(`Supreme Court judgments on ${inWords(old ?? of)}`);
  return list.filter((question) => !asked.some((earlier) => sameSearch(earlier, question))).slice(0, limit);
}
