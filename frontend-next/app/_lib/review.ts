// The review queue: how a reviewer names what should have been found, and when a report can become a test case.

import { ACT, isCode } from "./acts.ts";
import { ACTS_COVERED, actCovered } from "./filters.ts";
import { parseSection } from "./sections.ts";

const CONSTITUTION = "COI";
const OTHER_ACTS = ACTS_COVERED.filter(({ code }) => !isCode(code) && code !== CONSTITUTION);

/** "act:BNS:s103(2)" as it is typed: "BNS 103(2)". The name of a document stays as it is. */
export function typedPlace(anchor: string): string {
  const [, act, place] = /^act:([^:]+):[as](\d\S*)$/.exec(anchor) ?? [];
  if (!act) return anchor;
  if (act === CONSTITUTION) return `Article ${place}`;
  const name = isCode(act) ? ACT[act].spoken : actCovered(act)?.label;
  return name ? `${name} ${place}` : anchor;
}

/** What a source stands for as an expectation: its section or article, or the whole judgment and not one passage of it. */
export const placeOf = (anchor: string | null) => (!anchor || /^act:[^:]+:(?![as]\d)/.test(anchor) ? null : /^act:/.test(anchor) ? anchor : anchor.replace(/:pg?\d+$/, ""));

const ARTICLE = /^(?:the\s+)?(constitution(?:\s+of\s+india)?\s+)?(art(?:icle|\.)?\s*)?(\d+[a-z]*(?:\([^)]*\))*)(\s+(?:of\s+)?(?:the\s+)?constitution(?:\s+of\s+india)?)?$/i;

/** An address that was cut off can end in the middle of a sign, "sc%3": then it names nothing. */
function decoded(part: string): string | null {
  try {
    return decodeURIComponent(part);
  } catch {
    return null;
  }
}

function read(part: string, before: string | null): { act: string | null; anchor: string } | null {
  const judgment = /\/judgment\/([^\s#?/]+)/.exec(part);
  if (judgment) {
    const id = decoded(judgment[1]);
    return id ? { act: null, anchor: id } : null;
  }
  const law = /\/law\/([^\s#?/]+)\/([^\s#?/]+)/.exec(part);
  if (law && isCode(law[1])) {
    const section = decoded(law[2]);
    return section ? { act: law[1], anchor: `act:${law[1]}:s${section}` } : null;
  }
  if (/^(?:act:[^:\s]+:[as]\d\S*|(?:sc|hc|doc):\S+)$/.test(part)) return { act: null, anchor: part };

  const article = ARTICLE.exec(part);
  if (article && (article[1] || article[2] || article[4] || before === CONSTITUTION)) return { act: CONSTITUTION, anchor: `act:${CONSTITUTION}:a${article[3].toUpperCase()}` };

  const named = OTHER_ACTS.find(({ label }) => part.toLowerCase().includes(label.toLowerCase()));
  const { code, section, clause, words } = parseSection(named ? part.replace(new RegExp(named.label, "i"), " ") : part);
  const act = named?.code ?? code ?? before;
  return act && section && !words ? { act, anchor: `act:${act}:s${section}${clause}` } : null;
}

/** "BNS 103(2), 104; Article 21": sections, articles, judgments and addresses of pages, one after the other. */
export function readPlaces(text: string): { anchors: string[]; unread: string[] } {
  const anchors = new Set<string>();
  const unread: string[] = [];
  let act: string | null = null;
  for (const part of text.split(/[,;\n]+|\s+and\s+/i).map((piece) => piece.trim()).filter(Boolean)) {
    const place = read(part, act);
    if (place) anchors.add(place.anchor);
    else unread.push(part);
    act = place?.act ?? act;
  }
  return { anchors: [...anchors], unread };
}

export type Expected = { anchors: string[]; /** There must be no answer. */ abstain: boolean };

/** Why a report cannot become a test case; empty if it can. The service has the same rules. */
export function notACase({ question }: { question: string | null }, { anchors, abstain }: Expected): string {
  if (!question) return "The question was not shared, so this report cannot become a test case.";
  return anchors.length > 0 || abstain ? "" : "To make it a test case, say what is expected.";
}
