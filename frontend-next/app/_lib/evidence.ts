// Turns what a search found into the list of authorities that a page prints: names as a brief writes them, where to look
// them up, and what the words of the source are. Nothing here judges the law.

import type { Citation, Evidence, Found, LegalStatus } from "../api.ts";
import { ACT, isCode } from "./acts.ts";
import { longDate } from "./dates.ts";
import type { SectionRef } from "./sections.ts";

export type Authority = {
  number: number | null;
  /** Statutes and judgments are the law; everything else explains it or points to it (rule R1). */
  kind: "statute" | "judgment" | "notification" | "explanatory" | "reference";
  /** "Bharatiya Nyaya Sanhita, 2023" or "Supreme Court of India". */
  from: string;
  /** "103" for a section, empty for everything else. */
  section: string;
  /** "Punishment for murder" or "Sk. Yusuf v. State of West Bengal". */
  title: string;
  /** Short, for a list: "BNS s. 103(1)". */
  label: string;
  /** Where to look it up: "[2011] 8 S.C.R. 83, 2011 INSC 415 (Supreme Court of India, 14 June 2011), para 26". */
  reference: string;
  /** Set for a section of the six codes, which have pages of their own. */
  ref: SectionRef | null;
  citation: Citation | null;
  item: Evidence | null;
  /** On the day that was asked for. A source without a passage of its own can name a section that is shown under another number. */
  status: LegalStatus | null;
  /** A written answer need not name everything that was found. */
  used: boolean;
};

/** "act:IPC:s302" and "act:BNS:s103(1)" as sections of the six codes. */
export function sectionOf(anchor: string | null | undefined): SectionRef | null {
  const match = /^act:([A-Za-z]+):s(\d+[A-Z]*)/.exec(anchor ?? "");
  return match && isCode(match[1]) ? { code: match[1], section: match[2] } : null;
}

/** The service writes 2024-07-01 in its notes; a reader expects 1 July 2024. */
export const readable = (text: string) => text.replace(/\b\d{4}-\d{2}-\d{2}\b/g, (date) => longDate(date));

// ── Names of cases ───────────────────────────────────────────────────────────

const SMALL = new Set("a alias an and as at by etc for from in of on or the through thr to with".split(" "));
const TITLES = new Set("ANR DR JT LRS LTD MR MRS MS ORS PVT RS SH SHRI SK SMT ST".split(" "));
const ACRONYMS = new Set("AIIMS CBI CID CPI DIG ED FCI GAIL GNCTD IAS IB IOCL IPS ITO LIC NABARD NIA ONGC SAIL SBI SEBI SFIO SHO UCO UGC UOI UPSC UT".split(" "));

function word(raw: string, first: boolean): string {
  if (/^(?:\p{L}\.)+\p{L}?$/u.test(raw)) return raw;
  const bare = raw.replace(/\.$/, "");
  if (!first && SMALL.has(bare.toLowerCase())) return raw.toLowerCase();
  if (ACRONYMS.has(bare) || /^[IVX]+$/.test(bare) || bare.length === 1) return raw;
  // Letters without a vowel spell an acronym (BSNL, NCT), unless they shorten a word (LTD, SMT).
  if (!/[AEIOUY]/.test(bare) && !TITLES.has(bare) && bare === raw) return raw;
  return raw.toLowerCase().replace(/^\p{L}|(?<=^\p{L}['’])\p{L}/gu, (letter) => letter.toUpperCase());
}

/** "CRL.M.C./7811/2025": High Courts call a case by its number, and their titles begin with it. */
const CASE_NUMBER = String.raw`\S[^,]*?\/\d+\/\d{4}`;
const NUMBERED = new RegExp(`^${CASE_NUMBER} of (?=\\S)`);
/** Where the report or the number of a case begins, after its name. */
const REPORTED = new RegExp(`,\\s+(?=\\[\\d{4}\\]|${CASE_NUMBER}(?:\\s\\(|,|$))`);

/** The reports print names in capitals; a page that lists ten of them is easier to read in ordinary letters. */
export function caseName(title: string): string {
  const file = /^([A-Z]{4}\d{12})_/.exec(title);
  if (file) return `Case without a title, ${file[1]}`;
  const name = title.replace(NUMBERED, "").replace(/\s+/g, " ").trim().replace(/\s+(?:versus|v\.|vs\.?)$/i, "").replace(/\s+(?:versus|vs\.?)\s+/i, " v. ");
  if (/\p{Ll}/u.test(name.replace(/\sv\.\s/, ""))) return name;
  return name
    .split(" v. ")
    .map((party) => party.replace(/[\p{L}.'’]+/gu, (raw, at: number) => word(raw, at === 0)))
    .join(" v. ");
}

// ── The list ─────────────────────────────────────────────────────────────────

/** The text of a citation without the name that already stands above it. */
function referenceOf(citation: Citation | null, name: string): string {
  if (!citation) return "";
  const report = REPORTED.exec(citation.text);
  if (report) return citation.text.slice(report.index + report[0].length);
  return citation.text.startsWith(name) ? citation.text.slice(name.length).replace(/^[\s,.]+/, "") : citation.text;
}

function describe(citation: Citation | null, item: Evidence | null, headings: (ref: SectionRef) => string): Omit<Authority, "number" | "citation" | "item" | "status" | "used"> {
  const ref = sectionOf(item?.anchor ?? citation?.anchor);
  const title = item?.title ?? citation?.label ?? "";
  if (item && item.anchor.startsWith("act:")) {
    const [act, place = ""] = title.split(" › ");
    const [, section = "", heading = ""] = /^(?:Section|Article)\s+(\S+?)(?:\.\s+(.*))?$/.exec(place) ?? [];
    const from = ref ? ACT[ref.code].title : act.replace(/^The\s+/, "");
    // The service labels other Acts by the name of their file: "POCSO ACT 2012 s. 6(1)".
    const at = /\b(?:s|art)\. .+$/.exec(citation?.label ?? "")?.[0] ?? (section ? `s. ${section}` : place);
    return { kind: "statute", from, section, title: heading || (ref ? headings(ref) : ""), label: ref ? `${ref.code} ${at}` : `${from}, ${at}`, reference: citation?.text ?? "", ref };
  }
  if (item?.status === "judgment") {
    const name = caseName(title);
    const from = [sourceName(citation?.source ?? ""), longDate(citation?.issued_on)].filter(Boolean).join(", ");
    return { kind: "judgment", from, section: "", title: name, label: name, reference: referenceOf(citation, title), ref: null };
  }
  if (item) {
    const kind = item.status === "notification" ? "notification" : "explanatory";
    return { kind, from: sourceName(citation?.source ?? ""), section: "", title, label: title, reference: referenceOf(citation, title), ref: null };
  }
  // Named in a statement, without a passage of its own: the repealing section, the notification, the mapping table.
  const judgment = citation?.kind === "judgment";
  const name = judgment ? caseName(title.split(REPORTED)[0]) : title;
  return { kind: "reference", from: "", section: "", title: name, label: name, reference: referenceOf(citation, title), ref };
}

/** Everything that the result rests on, in the order of its numbers; passages that no number points to come last. */
export function authorities({ citations, evidence, answer, written }: Pick<Found, "citations" | "evidence"> & Partial<Pick<Found, "answer" | "written">>, headings: (ref: SectionRef) => string = () => ""): Authority[] {
  const named = written?.state === "answered" ? [...written.cited, ...(answer?.statements.flatMap((statement) => statement.citations) ?? [])] : null;
  const cited = [...citations]
    .sort((a, b) => a.number - b.number)
    .map((citation) => ({ number: citation.number as number | null, citation: citation as Citation | null, item: evidence.find((item) => item.citation === citation.number) ?? null }));
  const others = evidence.filter((item) => !cited.some((entry) => entry.item === item)).map((item) => ({ number: null, citation: null, item }));
  const statusOf = ({ citation, item }: (typeof cited)[number]) => (item ?? evidence.find(({ anchor }) => anchor === citation?.anchor))?.status ?? null;
  return [...cited, ...others].map((entry) => ({ ...entry, ...describe(entry.citation, entry.item, headings), status: statusOf(entry), used: !named || (entry.number !== null && named.includes(entry.number)) }));
}

/** "Controller of Publications, Government of India (The Gazette of India)" is known by its last three words. */
export function sourceName(source: string): string {
  const known = /\((?:The )?(Gazette of India|India Code)\)/.exec(source);
  return known ? known[1] : source.replace(/\s*\(via [^)]*\)$/, "");
}

/** A link to the page of a PDF; browsers open it there. */
export function sourceLink({ url, page }: Pick<Citation, "url" | "page">): string | null {
  if (!url) return null;
  return page && /\.pdf$/i.test(url) ? `${url}#page=${page}` : url;
}
