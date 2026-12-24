// The official correspondence table is printed in narrow columns, and its text came out of the PDF with the words broken at
// the ends of the lines: "Abetting commi-ssion", "with-out", "non- cognizable". They are mended here, for reading and for
// finding, until the service has them whole.

type Printed = { from_heading: string | null; to_heading: string | null; note: string };

/** Broken words that the table has nowhere whole, found by hand. */
const BROKEN = new Set([
  "ame-ricans", "compul-sory", "confisca-tion", "constitut-ing", "cumula-tive", "dis-appearance", "euro-peans", "ground-lessly", "in-sufficient", "intoxi-cation", "libe-ration",
  "miscon-ception", "nomi-nated", "per-sistent", "perma-nent", "recover-able", "satisfac-tory", "sub-mission", "supple-mented", "suppre-ssing", "trans-ported", "under-stood",
]);

/** For a text that quotes the table. A word is joined if the table has it whole somewhere, so "court-martial" and "non-payment" stay as they are. */
export function mender(rows: readonly Printed[]): (text: string) => string {
  const whole = new Set(rows.flatMap((row) => `${row.from_heading ?? ""} ${row.to_heading ?? ""} ${row.note}`.toLowerCase().match(/(?<![a-z-])[a-z]+(?![a-z-])/g) ?? []));
  return (text) => text
    .replace(/_{2,}/g, " ")
    .replace(/(?<=[a-z])(?:- | -)(?=[a-z])/gi, "-")
    .replace(/[a-z]+(?:-[a-z]+)+/gi, (word) => {
      const joined = word.replaceAll("-", "");
      return BROKEN.has(word.toLowerCase()) || (!/^non-/i.test(word) && whole.has(joined.toLowerCase())) ? joined : word;
    })
    .replace(/\s+/g, " ")
    .trim();
}

export function mendTable<Row extends Printed>(rows: readonly Row[]): Row[] {
  const mend = mender(rows);
  return rows.map((row) => ({ ...row, from_heading: row.from_heading && mend(row.from_heading), to_heading: row.to_heading && mend(row.to_heading), note: mend(row.note) }));
}
