// A search result in the form that a matter keeps. src/bharat_law/workspace/memo.py writes the memo from these fields.

import type { SavedAnswer, SearchResponse } from "../api.ts";
import { PLAIN, type Question, scopeWords } from "./filters.ts";
import { verdict } from "./status.ts";

/** The service refuses an answer above 200,000 bytes; the text of a whole schedule is the only thing that comes near. */
const MAX_TEXT = 12_000;

const quoted = (text: string) => text.trim().replace(/\s+/g, " ");

function written(result: SearchResponse): string {
  if (result.answer) {
    const statements = result.answer.statements.map(({ text, citations }) => `${text}${citations.map((number) => ` [${number}]`).join("")}`);
    const redline = result.answer.diff.map(({ op, text }) => (op === "same" ? text : op === "added" ? `**${text}**` : `~~${text}~~`)).join(" ");
    return [...statements, ...(redline ? [`Redline, with new words in bold and dropped words struck through: ${redline}`] : [])].join("\n\n");
  }
  if (["abstained", "clarify", "refused"].includes(verdict(result).state)) return result.gate.reasons.join(" ");
  const passages = result.citations.filter((citation) => citation.quote).map((citation) => `> ${quoted(citation.quote)}\n>\n> ${citation.text} [${citation.number}]`);
  return ["Passages found for this question. No answer was written from them.", ...passages].join("\n\n");
}

/** "Indian Penal Code, 1860 (IPC) › Section 302. Punishment for murder" as Act and section. */
function titleParts(title: string): { act: string; section: string } {
  const [act, section = ""] = title.split(" › ");
  return { act, section: section.replace(/^Section\s+/, "") };
}

/** `asked` says where it was searched: "not enough evidence" means little without that. The law's date is kept with the question. */
export function toSavedAnswer(result: SearchResponse, { scope, narrow }: Pick<Question, "scope" | "narrow"> = PLAIN): SavedAnswer {
  const limits = scopeWords({ scope, narrow, asOf: null });
  const relied = verdict(result).state !== "abstained";
  const url = (number: number | null) => result.citations.find((citation) => citation.number === number)?.url ?? null;
  return {
    answer: `${limits && `Limited search: ${limits.replace(/^Only/, "only")}.\n\n`}${written(result)}`,
    confidence_tier: result.gate.tier,
    // Citations are taken from the evidence itself, so each one has its source.
    citations: relied
      ? result.citations.map((citation) => ({ text: `[${citation.number}] ${citation.text}`, verified: true, source_urls: citation.url ? [citation.url] : [] }))
      : [],
    sources: result.evidence.map((item) => {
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
    citation_warnings: [...new Set([...(relied ? result.gate.reasons : []), ...result.warnings])],
    found: {
      ...(limits && { asked: { scope, narrow } }),
      route: result.route,
      answer: result.answer,
      gate: result.gate,
      warnings: result.warnings,
      citations: result.citations,
      evidence: result.evidence.map((item) => (item.text.length > MAX_TEXT ? { ...item, text: `${item.text.slice(0, MAX_TEXT)} …`, trimmed: true } : item)),
    },
  };
}
