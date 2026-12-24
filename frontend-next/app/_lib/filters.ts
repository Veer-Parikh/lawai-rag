// Where a question is searched, and how far that is narrowed. Each kind of source has its own limits: an Act has no year
// and no court, and a judgment has no subject. A limit that a source does not have is never sent, because the service
// would then find nothing and the reader would take that for an answer. Most reports have no year in the index, so there is
// no limit by year for them: it would hide them without a word.

import type { SearchFilters } from "../api.ts";
import { ACT, CODES, isCode } from "./acts.ts";
import { longDate } from "./dates.ts";
import type { SectionRef } from "./sections.ts";

export const SCOPES = {
  all: { label: "Everything", what: "everything", filters: {} },
  acts: { label: "Acts", what: "the Acts", filters: { tiers: ["t0", "t1"] } },
  judgments: { label: "Judgments", what: "judgments", filters: { tiers: ["t3", "t4"] } },
  reports: { label: "Reports", what: "reports and handbooks", filters: { tiers: ["t2"] } },
} as const satisfies Record<string, { label: string; what: string; filters: SearchFilters }>;

export type Scope = keyof typeof SCOPES;

/** The courts of the corpus: `name` is how the index spells them, `covers` what it has of them (docs/data/t3.md, t4.md). */
export const COURTS = {
  supreme: { name: "Supreme Court of India", label: "Supreme Court", covers: "From 1950 on" },
  delhi: { name: "High Court of Delhi", label: "Delhi High Court", covers: "Criminal cases, 2023 to 2025" },
} as const;
export type Court = keyof typeof COURTS;

/** The subjects under which reports are filed (src/bharat_law/sources/domains.py). Acts are chosen by name instead. */
export const SUBJECTS = {
  criminal: "Criminal law",
  constitutional: "Constitution",
  civil_procedure: "Civil procedure",
  family: "Family law",
  property: "Property",
  commercial: "Contracts and trade",
  banking_finance: "Banking and finance",
  tax: "Tax",
  labour: "Labour",
  environment: "Environment",
  administrative: "Administration",
  other: "Everything else",
} as const;
export type Subject = keyof typeof SUBJECTS;

/** The Acts whose text is in the index. An Act that is added to the corpus is added here (docs/data/t1.md). */
export const ACTS_COVERED: { code: string; label: string; /** On a plate. */ short: string; title: string }[] = [
  ...CODES.map((code) => ({ code, label: ACT[code].spoken, short: code, title: ACT[code].title })),
  { code: "COI", label: "Constitution", short: "Const.", title: "Constitution of India" },
  { code: "cpc-1908", label: "CPC", short: "CPC", title: "Code of Civil Procedure, 1908" },
  { code: "crpc-identification-act-2022", label: "Identification Act", short: "Ident.", title: "Criminal Procedure (Identification) Act, 2022" },
  { code: "dowry-prohibition-act-1961", label: "Dowry Prohibition Act", short: "Dowry", title: "Dowry Prohibition Act, 1961" },
  { code: "explosive-substances-act-1908", label: "Explosive Substances Act", short: "Expl.", title: "Explosive Substances Act, 1908" },
  { code: "it-act-2000", label: "IT Act", short: "IT Act", title: "Information Technology Act, 2000" },
  { code: "jj-act-2015", label: "Juvenile Justice Act", short: "JJ Act", title: "Juvenile Justice (Care and Protection of Children) Act, 2015" },
  { code: "ni-act-1881", label: "Negotiable Instruments Act", short: "NI Act", title: "Negotiable Instruments Act, 1881" },
  { code: "pmla-2002", label: "PMLA", short: "PMLA", title: "Prevention of Money-laundering Act, 2002" },
  { code: "pocso-act-2012", label: "POCSO Act", short: "POCSO", title: "Protection of Children from Sexual Offences Act, 2012" },
  { code: "pc-act-1988", label: "Prevention of Corruption Act", short: "PC Act", title: "Prevention of Corruption Act, 1988" },
];
export const actCovered = (code: string | undefined) => ACTS_COVERED.find((act) => act.code === code);
const actLabel = (code: string) => actCovered(code)?.label ?? code;

/** What is left out is not limited. */
export type Narrow = { acts?: string[]; court?: Court; subject?: Subject; from?: number; to?: number; cites?: SectionRef };
export type Question = { question: string; scope: Scope; asOf: string | null; narrow: Narrow };

/** How every question starts: everything is searched, for the law of today. */
export const PLAIN = { scope: "all", asOf: null, narrow: {} } as const satisfies Omit<Question, "question">;

const FIELDS: Record<Scope, readonly (keyof Narrow)[]> = {
  all: [],
  acts: ["acts"],
  judgments: ["court", "from", "to", "cites"],
  reports: ["subject"],
};
export const fieldsOf = (scope: Scope) => FIELDS[scope];

/** The limits that this kind of source has. */
export const keepFor = (scope: Scope, narrow: Narrow): Narrow =>
  Object.fromEntries(Object.entries(narrow).filter(([field, value]) => FIELDS[scope].includes(field as keyof Narrow) && value !== undefined && !(Array.isArray(value) && value.length === 0)));

export const isNarrowed = (narrow: Narrow) => limitsOf(narrow).length > 0;

export function toFilters({ scope, asOf, narrow }: Omit<Question, "question">): SearchFilters {
  const { acts, court, subject, from, to, cites } = keepFor(scope, narrow);
  return {
    ...(SCOPES[scope].filters as SearchFilters),
    ...(acts && { act_codes: acts }),
    ...(court && { courts: [COURTS[court].name] }),
    ...(subject && { domains: [subject] }),
    ...(from && { year_from: from }),
    ...(to && { year_to: to }),
    ...(cites && { cited_sections: [`act:${cites.code}:s${cites.section}`] }),
    ...(asOf && { as_of: asOf }),
  };
}

// ── In words ─────────────────────────────────────────────────────────────────

const years = ({ from, to }: Narrow) => (from && to ? (from === to ? `${from}` : `${from} to ${to}`) : from ? `from ${from}` : to ? `up to ${to}` : "");

/** Each limit with its name, for a line of text and for the buttons that take it away. */
export function limitsOf(narrow: Narrow): { key: string; label: string }[] {
  const { acts = [], court, subject, cites } = narrow;
  return [
    ...acts.map((code) => ({ key: `act:${code}`, label: actLabel(code) })),
    { key: "court", label: court ? COURTS[court].label : "" },
    { key: "subject", label: subject ? SUBJECTS[subject] : "" },
    { key: "years", label: years(narrow) },
    { key: "cites", label: cites ? `citing ${isCode(cites.code) ? ACT[cites.code].spoken : cites.code} ${cites.section}` : "" },
  ].filter(({ label }) => label);
}

/** The same limits without the one of this key. */
export function without(narrow: Narrow, key: string): Narrow {
  const { acts, court, subject, from, to, cites } = narrow;
  const left = acts?.filter((code) => key !== `act:${code}`);
  return {
    ...(left?.length && { acts: left }),
    ...(court && key !== "court" && { court }),
    ...(subject && key !== "subject" && { subject }),
    ...(from && key !== "years" && { from }),
    ...(to && key !== "years" && { to }),
    ...(cites && key !== "cites" && { cites }),
  };
}

const capital = (text: string) => text.replace(/^./, (first) => first.toUpperCase());

/** "Only judgments, Supreme Court, from 2010", or nothing when that is how every question starts. */
export function scopeWords({ scope, asOf, narrow }: Omit<Question, "question">): string {
  const words = [scope !== "all" && `only ${SCOPES[scope].what}`, ...limitsOf(keepFor(scope, narrow)).map(({ label }) => label), asOf && `law as on ${longDate(asOf)}`];
  return capital(words.filter(Boolean).join(", "));
}

// ── Years as they are typed ──────────────────────────────────────────────────

export const FIRST_YEAR = 1950;

export function yearProblem(from: string, to: string, thisYear: number): string {
  const wrong = [from, to].some((year) => year && !(/^\d{4}$/.test(year) && Number(year) >= FIRST_YEAR && Number(year) <= thisYear));
  if (wrong) return `Give a year between ${FIRST_YEAR} and ${thisYear}.`;
  return from && to && Number(from) > Number(to) ? "The first year is after the last one." : "";
}
