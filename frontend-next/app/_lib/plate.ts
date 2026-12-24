// The plate of a source: the two or three signs by which a lawyer calls it, "103 BNS" or "2011 SC".

import { type Domain, domainOf } from "./acts.ts";
import type { Authority } from "./evidence.ts";
import { actCovered } from "./filters.ts";
import { isWithdrawn } from "./status.ts";

export type PlateText = { big: string; small: string; domain: Domain; withdrawn: boolean; /** Only explains the law. */ quiet: boolean };

const year = (text: string) => /\b(1[89]|20)\d{2}\b/.exec(text)?.[0] ?? "";

/** An Act that this page does not know yet goes by the first word of its name: "POCSO ACT 2012" is "POCSO". */
const shortAct = (anchor: string | null | undefined, name: string) =>
  actCovered(/^act:([^:]+):/.exec(anchor ?? "")?.[1])?.short ?? name.replace(/^the\s+/i, "").split(/[\s,]+/)[0] ?? "Act";

/** "act:ni-act-1881:s138" is 138. */
const placeIn = (anchor: string | null | undefined) => /^act:[^:]+:[a-z](\d+[A-Za-z-]*)/.exec(anchor ?? "")?.[1];

export function plateOf({ kind, section, from, title, reference, ref, item, citation, status }: Authority): PlateText {
  const base = { domain: domainOf(ref?.code), withdrawn: isWithdrawn(status), quiet: false };
  if (ref) return { ...base, big: ref.section, small: ref.code };
  const anchor = item?.anchor ?? citation?.anchor;
  if (kind === "statute" || citation?.kind === "statute") return { ...base, big: section || placeIn(anchor) || "Act", small: shortAct(anchor, from || title) };
  if (kind === "judgment" || citation?.kind === "judgment") {
    return { ...base, big: year(citation?.issued_on ?? "") || year(reference) || "Case", small: /high court/i.test(from || reference) ? "High Ct" : "SC" };
  }
  if (kind === "notification" || citation?.kind === "notification" || citation?.kind === "instrument") return { ...base, big: year(citation?.issued_on ?? "") || year(title) || "S.O.", small: "Gazette" };
  const number = /Report No\. (\d+)|\b(\d+)(?:st|nd|rd|th) Report/.exec(title);
  return { ...base, quiet: true, big: number?.[1] ?? number?.[2] ?? "Table", small: number ? "Report" : "Old, new" };
}
