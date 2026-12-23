// The six Acts this tool covers: names people type, and which Act replaced which.
// Dates and legal status are never kept here; they come from the API (rule R11).

export const CODES = ["IPC", "CrPC", "IEA", "BNS", "BNSS", "BSA"] as const;
export type Code = (typeof CODES)[number];

type ActName = {
  /** How a lawyer says it in running text: "Evidence Act". */
  spoken: string;
  title: string;
  /** The name in Hindi, for the Acts that Parliament named in it. */
  native?: string;
  era: "old" | "new";
  /** The Act on the other side of the 2023 change. */
  other: Code;
  aliases: string[];
};

export const ACT: Record<Code, ActName> = {
  IPC: {
    spoken: "IPC",
    title: "Indian Penal Code, 1860",
    era: "old",
    other: "BNS",
    aliases: ["indian penal code", "penal code", "i.p.c.", "i.p.c", "ipc"],
  },
  CrPC: {
    spoken: "CrPC",
    title: "Code of Criminal Procedure, 1973",
    era: "old",
    other: "BNSS",
    aliases: ["code of criminal procedure", "criminal procedure code", "cr.p.c.", "cr.p.c", "cr. p. c.", "crpc", "cr pc"],
  },
  IEA: {
    spoken: "Evidence Act",
    title: "Indian Evidence Act, 1872",
    era: "old",
    other: "BSA",
    aliases: ["indian evidence act", "evidence act", "i.e.a.", "iea"],
  },
  BNS: {
    spoken: "BNS",
    title: "Bharatiya Nyaya Sanhita, 2023",
    native: "भारतीय न्याय संहिता",
    era: "new",
    other: "IPC",
    aliases: ["bharatiya nyaya sanhita", "nyaya sanhita", "b.n.s.", "b.n.s", "bns"],
  },
  BNSS: {
    spoken: "BNSS",
    title: "Bharatiya Nagarik Suraksha Sanhita, 2023",
    native: "भारतीय नागरिक सुरक्षा संहिता",
    era: "new",
    other: "CrPC",
    aliases: ["bharatiya nagarik suraksha sanhita", "nagarik suraksha sanhita", "b.n.s.s.", "b.n.s.s", "bnss"],
  },
  BSA: {
    spoken: "BSA",
    title: "Bharatiya Sakshya Adhiniyam, 2023",
    native: "भारतीय साक्ष्य अधिनियम",
    era: "new",
    other: "IEA",
    aliases: ["bharatiya sakshya adhiniyam", "sakshya adhiniyam", "b.s.a.", "b.s.a", "bsa"],
  },
};

/** What a law is about. Each domain has its own colour on every page; "other" is every other Act and the judgments. */
export type Domain = "offences" | "procedure" | "evidence" | "other";

/** Old Act, new Act and what they are about, in the order lawyers list them. */
export const PAIRS = [
  { old: "IPC", new: "BNS", subject: "Offences", domain: "offences" },
  { old: "CrPC", new: "BNSS", subject: "Procedure", domain: "procedure" },
  { old: "IEA", new: "BSA", subject: "Evidence", domain: "evidence" },
] as const satisfies readonly { old: Code; new: Code; subject: string; domain: Domain }[];

export type Pair = (typeof PAIRS)[number];

export const isCode = (value: unknown): value is Code => CODES.includes(value as Code);

/** "ipc" or "crpc" in a link, as the API spells it. */
export function toCode(value: string | null | undefined): Code | null {
  const wanted = value?.trim().toLowerCase();
  return CODES.find((code) => code.toLowerCase() === wanted) ?? null;
}

export const pairOf = (code: Code): Pair => PAIRS.find((pair) => pair.old === code || pair.new === code) ?? PAIRS[0];

export const domainOf = (code: Code | null | undefined): Domain => (code ? pairOf(code).domain : "other");
