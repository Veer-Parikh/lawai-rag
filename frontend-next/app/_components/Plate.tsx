import Link from "next/link";
import type { ReactNode } from "react";
import { domainOf } from "../_lib/acts";
import { useSectionIndex } from "../_lib/data";
import type { PlateText } from "../_lib/plate";
import { refKey, sectionHref, type SectionRef } from "../_lib/sections";
import { isWithdrawn, statusOn } from "../_lib/status";
import { StatusTag } from "./basics";
import styles from "./Plate.module.css";

/** A source at a glance: its number and its Act, painted in the colour of its domain, or bare concrete once it is repealed. */
export function Plate({ big, small, domain, withdrawn, quiet }: PlateText) {
  return (
    <span className={`${styles.plate} ${withdrawn ? "boards" : ""}`} data-domain={domain} data-quiet={quiet || undefined} data-withdrawn={withdrawn || undefined} data-long={big.length > 3 || undefined} aria-hidden="true">
      <strong>{big}</strong><span>{small}</span>
    </span>
  );
}

/** A section as a large plate that opens its page: what an answer about one or two sections is about. */
export function SectionPlate({ of, status, asOf, note }: { of: SectionRef; status?: string | null; /** The day of the status, if it is not today. */ asOf?: string | null; note?: ReactNode }) {
  const heading = useSectionIndex().find((entry) => refKey(entry) === refKey(of))?.heading;
  const withdrawn = isWithdrawn(status);
  return (
    <Link href={sectionHref(of)} className={`${styles.large} ${withdrawn ? "boards" : ""}`} data-domain={domainOf(of.code)} data-withdrawn={withdrawn || undefined}>
      <span className={styles.act}>{of.code}</span>
      <strong className={styles.number}>{of.section}</strong>
      <span className={styles.name}>{heading}</span>
      {status && <StatusTag status={status}>{statusOn(status, asOf)}</StatusTag>}
      {note && <span className={styles.note}>{note}</span>}
    </Link>
  );
}
