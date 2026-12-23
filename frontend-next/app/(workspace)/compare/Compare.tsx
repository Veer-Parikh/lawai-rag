"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useState } from "react";
import { setAddress, usePageTitle, useSectionInAddress } from "../../_lib/address";
import { ACT } from "../../_lib/acts";
import { rangeText, refText, sectionHref, type SectionRef } from "../../_lib/sections";
import { Correspondence } from "../../_components/Correspondence";
import { Redline } from "../../_components/Redline";
import { SectionField } from "../../_components/SectionField";
import { ChangeSummary, SectionLinks, Spread, type SpreadData, useSpread } from "../../_components/Spread";
import styles from "./compare.module.css";
import { Versions } from "./Versions";

const EXAMPLES: SectionRef[] = [
  { code: "IPC", section: "420" }, { code: "IPC", section: "376" }, { code: "CrPC", section: "41" }, { code: "CrPC", section: "167" }, { code: "IEA", section: "65B" },
];

export function CompareHeadline({ of, onChoose = () => {} }: { of: SectionRef | null; onChoose?: (ref: SectionRef) => void }) {
  return (
    <h1 className="title">
      <SectionField value={of} onChoose={onChoose} />
      {of && ACT[of.code].era === "new" ? " and what it replaced" : " and what replaced it"}
    </h1>
  );
}

/** Both texts as one, the way a lawyer redlines a draft. */
function OneText({ of, data }: { of: SectionRef; data: SpreadData }) {
  const { comparison, match } = data;
  if (!comparison) return null;
  const [old, fresh] = [data.old.map((leaf) => leaf.ref), data.fresh.map((leaf) => leaf.ref)];
  const named = (refs: SectionRef[]) => refs[0] && `${ACT[refs[0].code].spoken} ${rangeText(refs, 9)}`;
  return (
    <section className={styles.redline} aria-label="One text">
      <h2>{named(old)} changed into {named(match && ACT[of.code].era === "old" ? match.refs : fresh)}</h2>
      <Redline parts={comparison.ops} />
    </section>
  );
}

function Pair({ of }: { of: SectionRef }) {
  const data = useSpread(of);
  const [one, setOne] = useState(false);
  const { match, company, comparison, loading, error } = data;
  const partner = match?.sections.length === 1 ? match.sections[0] : null;
  // With other sections in the same text, one redline would be full of words that nobody asked about.
  const redline = !!comparison && company.length === 0;

  return (
    <>
      <div aria-live="polite">{!error && !(loading && !match) && <Correspondence of={of} match={match} />}</div>
      <div className={styles.bar}>
        <ChangeSummary of={of} data={data} />
        {comparison && (
          redline ? (
            <div className="choices" role="group" aria-label="How to show the difference">
              <button type="button" aria-pressed={!one} onClick={() => setOne(false)}>Two pages</button>
              <button type="button" aria-pressed={one} onClick={() => setOne(true)}>One redline</button>
            </div>
          ) : (
            partner && <p>To see everything that went into it, <Link className="link" href={sectionHref("/compare", partner)}>open {refText(partner)}</Link></p>
          )
        )}
      </div>
      {one && redline ? <OneText of={of} data={data} /> : <Spread of={of} data={data} />}
      <div className={styles.after}>
        {comparison && (
          <p>
            Only words are compared, not punctuation, case or numbering. Text that moved to another place shows as dropped in one and added in the other.
            A comparison of words does not say whether the effect of the law changed.
          </p>
        )}
        <div className="actions">
          <Link className="link" href={sectionHref("/crosswalk", of)}>Find {refText(of)} in the crosswalk</Link>
          <Link className="link" href={sectionHref("/timeline", of)}>History of {refText(of)}</Link>
          {match && match.sections.length > 0 && !data.tooMany && (
            <span>History of {ACT[match.sections[0].code].spoken} <SectionLinks refs={match.sections} path="/timeline" /></span>
          )}
        </div>
      </div>
    </>
  );
}

export function Compare() {
  const [of, choose] = useSectionInAddress();
  const versions = useSearchParams().get("view") === "versions";
  usePageTitle(versions ? "Two versions of one Act" : of && `${refText(of)} compared`);

  const views = (
    <div className={`${styles.views} choices`} role="group" aria-label="What to compare">
      <button type="button" aria-pressed={!versions} onClick={() => setAddress({ view: null })}>Old and new law</button>
      <button type="button" aria-pressed={versions} onClick={() => setAddress({ view: "versions" })}>Two versions of one Act</button>
    </div>
  );

  if (versions) return <><h1 className="title">Two versions of one Act</h1>{views}<Versions /></>;
  return (
    <>
      <CompareHeadline of={of} onChoose={choose} />
      {views}
      {of ? (
        <Pair key={refText(of)} of={of} />
      ) : (
        <div className={styles.start}>
          <p className="lede">Type a section of the IPC, CrPC, Evidence Act, BNS, BNSS or BSA in the headline. Both texts open side by side with the words that differ marked.</p>
          <p className="actions">
            For example:
            {EXAMPLES.map((ref) => <button key={refText(ref)} type="button" className="link" onClick={() => choose(ref)}>{ACT[ref.code].spoken} {ref.section}</button>)}
          </p>
        </div>
      )}
    </>
  );
}
