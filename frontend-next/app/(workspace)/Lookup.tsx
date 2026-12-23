"use client";

import Link from "next/link";
import { useSectionInAddress } from "../_lib/address";
import { ACT } from "../_lib/acts";
import { refText, sectionHref, type SectionRef } from "../_lib/sections";
import { Correspondence } from "../_components/Correspondence";
import { SectionField } from "../_components/SectionField";
import { ChangeSummary, Spread, useSpread } from "../_components/Spread";
import styles from "./home.module.css";

const START: SectionRef = { code: "IPC", section: "302" };

/** One that moved, one that became two, one that was dropped, one that is new. */
const EXAMPLES: SectionRef[] = [
  { code: "CrPC", section: "154" }, { code: "IEA", section: "65B" }, { code: "IPC", section: "498A" }, { code: "IPC", section: "124A" }, { code: "BNS", section: "111" },
];

export function LookupHeadline({ of, onChoose = () => {} }: { of: SectionRef | null; onChoose?: (ref: SectionRef) => void }) {
  const old = !of || ACT[of.code].era === "old";
  return (
    <h1 className="title">
      {old ? "Where is " : "Where did "}
      <SectionField value={of} onChoose={onChoose} />
      {old ? " now?" : " come from?"}
    </h1>
  );
}

/** The question that most people arrive with, answered on the first screen. */
export function Lookup() {
  const [chosen, choose] = useSectionInAddress();
  const of = chosen ?? START;
  const data = useSpread(of);
  const { match, loading, error } = data;
  const partner = match?.sections.length === 1 ? match.sections[0] : null;

  return (
    <>
      <LookupHeadline of={of} onChoose={choose} />
      <div className={styles.answer} aria-live="polite">
        {!error && !(loading && !match) && <Correspondence of={of} match={match} path="/timeline" />}
      </div>
      <Spread key={refText(of)} of={of} data={data} limit={900} />
      <div className={styles.after}>
        <ChangeSummary of={of} data={data} />
        <div className="actions">
          {data.comparison && <Link className="link" href={sectionHref("/compare", of)}>Compare them closely</Link>}
          <Link className="link" href={sectionHref("/timeline", of)}>History of {refText(of)}</Link>
          {partner && <Link className="link" href={sectionHref("/timeline", partner)}>History of {refText(partner)}</Link>}
        </div>
      </div>
      <p className={styles.examples}>
        Type another section in the headline, or a word from its heading. For example:{" "}
        {EXAMPLES.map((ref) => (
          <button key={refText(ref)} type="button" className="link" onClick={() => { choose(ref); window.scrollTo({ top: 0 }); }}>
            {ACT[ref.code].spoken} {ref.section}
          </button>
        ))}
      </p>
    </>
  );
}
