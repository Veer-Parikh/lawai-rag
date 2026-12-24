// A search result in the form that a matter keeps. src/bharat_law/workspace/memo.py writes the memo from these fields.

import type { Found, SavedAnswer, Tier } from "../api.ts";
import { PLAIN, type Question, scopeWords } from "./filters.ts";
import { markdown } from "./prose.ts";
import { type Verdict, verdict } from "./status.ts";
import { noticesOf, pointsOf, toldOf } from "./written.ts";

/** The service refuses an answer above 200,000 bytes; the text of a whole schedule is the only thing that comes near. */
const MAX_TEXT = 12_000;

const CUT = "Only the beginning of this text was kept with the result.";

const quoted = (text: string) => text.trim().replace(/\s+/g, " ");

const imprint = (model: string) => `Written by a language model (${model}) from the numbered sources, and checked against them.`;

function textOf(found: Found): string {
  const { answer, written, gate, citations } = found;
  const prose = written?.state === "answered" ? [imprint(written.model), markdown(written.text), ...noticesOf(found).map(({ number, text }) => `${text}${number === null ? "" : ` [${number}]`}`)] : [];
  if (answer) {
    const redline = answer.diff.map(({ op, text }) => (op === "same" ? text : op === "added" ? `**${text}**` : `~~${text}~~`)).join(" ");
    return [...toldOf(found), ...(redline ? [`Redline, with new words in bold and dropped words struck through: ${redline}`] : []), ...prose].join("\n\n");
  }
  if (prose.length > 0) return prose.join("\n\n");
  const { state } = verdict(found);
  if (state === "abstained" || state === "clarify" || state === "refused") return written?.text || gate.reasons.join(" ");
  const passages = citations.filter((citation) => citation.quote).map((citation) => `> ${quoted(citation.quote)}\n>\n> ${citation.text} [${citation.number}]`);
  const why = state === "withheld" ? "An answer was written and withheld, because it could not be confirmed from the sources. These are passages that were found for this question." : "Passages found for this question. No answer was written from them.";
  return [why, ...passages].join("\n\n");
}

/** What the text rests on. The records name every source they use; a written text names some of those that it was given. */
function citedIn({ answer, written, citations }: Found) {
  return answer || written?.state !== "answered" ? citations : citations.filter(({ number }) => written.cited.includes(number));
}

/** "Indian Penal Code, 1860 (IPC) › Section 302. Punishment for murder" as Act and section. */
function titleParts(title: string): { act: string; section: string } {
  const [act, section = ""] = title.split(" › ");
  return { act, section: section.replace(/^Section\s+/, "") };
}

/** The memo knows three words: HIGH is supported, MEDIUM is supported with points to check, LOW is not answered. */
const TIER: Partial<Record<Verdict["state"], Tier>> = { supported: "HIGH", incomplete: "MEDIUM" };

/** `asked` says where it was searched: "not enough evidence" means little without that. The law's date is kept with the question. */
export function toSavedAnswer(result: Found, { scope, narrow }: Pick<Question, "scope" | "narrow"> = PLAIN): SavedAnswer {
  const limits = scopeWords({ scope, narrow, asOf: null });
  const { state } = verdict(result);
  const relied = state !== "abstained";
  const doubts = state === "withheld" ? result.gate.reasons : pointsOf(result);
  const url = (number: number | null) => result.citations.find((citation) => citation.number === number)?.url ?? null;
  return {
    answer: `${limits && `Limited search: ${limits.replace(/^Only/, "only")}.\n\n`}${textOf(result)}`,
    confidence_tier: TIER[state] ?? "LOW",
    // Citations are taken from the evidence itself, so each one has its source.
    citations: relied
      ? citedIn(result).map((citation) => ({ text: `[${citation.number}] ${citation.text}`, verified: true, source_urls: citation.url ? [citation.url] : [] }))
      : [],
    // An answer from the records can rest on a notification alone, and the memo takes a result without sources for no answer.
    sources: result.answer && result.evidence.length === 0 ? result.citations.map(({ text, url: address }) => ({ source_file: text, source_url: address })) : result.evidence.map((item) => {
      const { act, section } = titleParts(item.title);
      const statute = item.anchor.startsWith("act:");
      return {
        act_name: statute ? act : null,
        case_name: item.status === "judgment" ? item.title : null,
        source_file: statute || item.status === "judgment" ? null : item.title,
        section: statute ? section : null,
        legal_status: item.status,
        effective_date: null,
        source_url: url(item.citation),
      };
    }),
    citation_warnings: [...new Set([...(relied ? doubts : []), ...result.warnings])],
    found: {
      ...(limits && { asked: { scope, narrow } }),
      route: result.route,
      answer: result.answer,
      ...(result.written && { written: result.written }),
      gate: result.gate,
      warnings: result.warnings,
      citations: result.citations,
      evidence: result.evidence.map((item) => (item.text.length > MAX_TEXT ? { ...item, text: `${item.text.slice(0, MAX_TEXT)} …`, trimmed: true, notes: [...item.notes, CUT] } : item)),
    },
  };
}
