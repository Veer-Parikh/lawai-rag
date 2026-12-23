import Link from "next/link";
import type { CrosswalkRow } from "../api";
import { ACT } from "../_lib/acts";
import { shortDate } from "../_lib/dates";
import { baseSection, codesHref, type Counterparts, type Mapping, newSide, oldSide, rangeText, refText, sectionHref, type SectionRef } from "../_lib/sections";
import { RelationTag, Tag } from "./basics";
import styles from "./Correspondence.module.css";

const SHOWN = 4;

/** What the table notes about a row, unless it only repeats the relation. */
export function rowNote({ note }: Pick<Mapping, "note">): string {
  const text = note.trim().replace(/^Grouped in source:[^.]*\.\s*/, "").replace(/^New Provision\s+/i, "");
  return /^(?:no change|deleted|omitted|new(?: provision)?)?\.?$/i.test(text) ? "" : text;
}

export function CheckedTag({ row }: { row: Pick<CrosswalkRow, "verified" | "verified_by" | "verified_at"> }) {
  if (!row.verified) return <Tag sign="open">Not checked against the Gazette</Tag>;
  return <Tag sign="full">Checked{row.verified_by && ` by ${row.verified_by}`}{row.verified_at && ` on ${shortDate(row.verified_at)}`}</Tag>;
}

/** Where a section went, or where it came from: the answer itself, then how far it has been checked. */
export function Correspondence({ of, match }: { of: SectionRef; match: Counterparts | null }) {
  if (!match) {
    return (
      <div className={styles.answer}>
        <p className={styles.line}><strong>Not in the table.</strong></p>
        <p className={styles.note}>
          The table behind it does not name {refText(of)}, so it cannot say what corresponds to it. That does not mean that the section was dropped.
        </p>
      </div>
    );
  }
  const rows = match.rows as CrosswalkRow[];
  if (match.alone) {
    return (
      <div className={styles.answer}>
        <p className={styles.line}><strong>{match.era === "old" ? "It was not carried over." : "It is new."}</strong></p>
        <CheckedTag row={rows[0]} />
      </div>
    );
  }
  if (match.grouped) {
    return (
      <div className={styles.answer}>
        <p className={styles.line}>
          <strong>{ACT[match.sections[0].code].spoken} {rangeText(match.refs)}</strong> {match.era === "old" ? "took it in with others." : "went into it and others."}
        </p>
        <p className={styles.tags}><RelationTag relation={rows[0].relation} /><CheckedTag row={rows[0]} /></p>
        <p className={styles.note}>
          The table lists several old and new sections together here and does not say which became which. {rowNote(rows[0])}
        </p>
      </div>
    );
  }
  const [here, there] = match.era === "old" ? [oldSide, newSide] : [newSide, oldSide];
  const linked = rows.filter((row) => there(row));
  const unlinked = rows.filter((row) => !there(row));
  return (
    <div className={styles.answer}>
      <ul className={linked.length > 1 ? styles.several : undefined}>
        {linked.slice(0, SHOWN).map((row) => {
          const ref = there(row)!;
          const mine = here(row)!;
          const heading = match.era === "old" ? row.to_heading : row.from_heading;
          return (
            <li key={row.id} className={styles.row}>
              <p className={styles.line}>
                {match.era === "old" ? "Became" : "Came from"} <Link href={sectionHref(ref)}><strong>{refText(ref)}</strong></Link>{heading && `, ${heading}`}
              </p>
              <p className={styles.tags}>
                <RelationTag relation={row.relation} />
                <CheckedTag row={row} />
              </p>
              {(rowNote(row) || mine.section !== baseSection(mine.section)) && (
                <p className={styles.note}>
                  {mine.section !== baseSection(mine.section) && `${match.era === "old" ? "For" : "In"} ${mine.section}. `}
                  {rowNote(row)}
                </p>
              )}
            </li>
          );
        })}
      </ul>
      {linked.length > SHOWN && (
        <p className={styles.note}>
          And {linked.length - SHOWN} more rows. <Link className="link" href={codesHref(of)}>See all of them in Codes</Link>
        </p>
      )}
      {unlinked.map((row) => (
        <p key={row.id} className={styles.note}>
          {`${refText((match.era === "new" ? newSide(row) : oldSide(row))!)} ${match.era === "new" ? "is new" : "was not carried over"}. ${rowNote(row)}`}
        </p>
      ))}
    </div>
  );
}
