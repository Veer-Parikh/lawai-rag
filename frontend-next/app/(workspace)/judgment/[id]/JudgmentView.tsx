"use client";

import Link from "next/link";
import { type FormEvent, Fragment, useEffect, useId, useMemo, useState, useSyncExternalStore } from "react";
import { isStatus, type Judgment, type JudgmentPassage } from "../../../api";
import { ACT, domainOf } from "../../../_lib/acts";
import { pieces } from "../../../_lib/bare-act";
import { useTalk } from "../../../_lib/conversation";
import { useJudgment } from "../../../_lib/data";
import { longDate, shortDate } from "../../../_lib/dates";
import { caseName, sourceName } from "../../../_lib/evidence";
import { citedByAct, citeCase, findPlace, forgetWords, layoutPassage, missingPlace, partiesOf, wordsFor } from "../../../_lib/judgment";
import { locateQuote } from "../../../_lib/quote";
import { sectionHref } from "../../../_lib/sections";
import { Empty, Loading, Note, Problem } from "../../../_components/basics";
import { CopyButton } from "../../../_components/CopyButton";
import styles from "./judgment.module.css";

const onHash = (listener: () => void) => {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
};
/** "p26" in "…#p26". */
const useHash = () => useSyncExternalStore(onHash, () => window.location.hash.slice(1), () => "");

/** The judges and the parties are in capitals in the records of the courts. */
const people = (names: string) => names.split(/\s*,\s*/).filter(Boolean).map(caseName).join(", ");

function Head({ judgment }: { judgment: Judgment }) {
  const { title, court, citation, case_id: number, decided_on: decided, judge, file, url, source, retrieved_on: retrieved, licence } = judgment;
  const parties = partiesOf(title);
  const facts: [string, string][] = [
    [citation ? "Reported as" : "Number", [citation, number].filter(Boolean).join(", ")],
    ["Decided on", longDate(decided)],
    [judge?.includes(",") ? "Judges" : "Judge", people(judge ?? "")],
  ];
  return (
    <header className={styles.head}>
      <div className={styles.wall} data-domain="other">
        <p>{court}</p>
        <h1 data-long={title.length > 90 || undefined}>
          {parties.map((party, index) => <Fragment key={party}>{index > 0 && <span className={styles.versus}> v. </span>}<span>{party}</span></Fragment>)}
        </h1>
      </div>
      <div className="plane">
        <dl className={styles.facts}>
          {facts.filter(([, value]) => value).map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
          <div><dt>Source</dt><dd>{sourceName(source)}. Our copy is from {shortDate(retrieved)}.</dd></div>
        </dl>
        <div className={`actions no-print ${styles.do}`}><CopyButton text={citeCase(judgment)}>Copy the citation</CopyButton></div>
        <details className={styles.file}>
          <summary>Where to find the PDF</summary>
          <p>
            {file && <>It is the file <span className="mono">{file}</span> in an archive of the AWS Open Data registry. </>}
            <a href={url} rel="noreferrer">Download the archive</a>, a large file with many judgments. Licence: {licence}.
          </p>
        </details>
      </div>
    </header>
  );
}

/** What the judgment names, as openings that lead to the sections. */
function Cited({ anchors }: { anchors: string[] }) {
  const acts = useMemo(() => citedByAct(anchors), [anchors]);
  if (acts.length === 0) return null;
  return (
    <section className="plane" aria-labelledby="cited-title">
      <h2 id="cited-title" className="heading">Sections it names</h2>
      <p className={styles.small}>Found by a computer in the text, so one can be missing. A judgment can also name a section only to set it aside.</p>
      <dl className={styles.cited}>
        {acts.map(({ code, title, articles, sections }) => (
          <div key={code}>
            <dt>{title}</dt>
            <dd>
              <ul>
                {sections.map(({ number, ref }) => (
                  <li key={number}>
                    {ref ? (
                      <Link href={sectionHref(ref)} className={ACT[ref.code].era === "old" ? "boards" : undefined} data-domain={domainOf(ref.code)} data-old={ACT[ref.code].era === "old" || undefined}>
                        <span className="sr-only">Section </span>{number}
                      </Link>
                    ) : <span><span className="sr-only">{articles ? "Article " : "Section "}</span>{number}</span>}
                  </li>
                ))}
              </ul>
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

/** Whoever goes on with the keyboard, or listens, goes on from there. A focus that is somewhere else already is left alone. */
function showPassage(passage: HTMLElement | null, asked = false) {
  passage?.scrollIntoView({ block: "start" });
  if (asked || document.activeElement === document.body) passage?.focus({ preventScroll: true });
}

const NUMBER = /^\s*\d{1,3}\s*\.\s+/;

/** The words of the court as they are in the PDF; the number of the paragraph hangs in the margin and is its address. */
function Passage({ passage, id, meant, words, newPage, judgment }: { passage: JudgmentPassage; id: string; meant: boolean; words: string; newPage: boolean; judgment: Judgment }) {
  const { text, paragraph, page } = passage;
  const blocks = useMemo(() => layoutPassage(text), [text]);
  const marks = useMemo(() => (meant && words ? locateQuote(text, words) : []), [meant, words, text]);
  const lead = paragraph ? (NUMBER.exec(text)?.[0].length ?? 0) : 0;
  return (
    <div id={id} className={styles.passage} data-meant={meant || undefined} tabIndex={-1}>
      <div className={styles.margin}>
        {paragraph && <a href={`#${id}`} aria-label={`Paragraph ${paragraph}`} onClick={forgetWords}>{paragraph}</a>}
        {newPage && <span>page {page}</span>}
      </div>
      <div className={styles.words}>
        {blocks.map((block, index) => (
          <p key={block.start}>
            {pieces(text, index === 0 ? { ...block, start: block.start + lead } : block, marks).map((piece) => {
              const said = text.slice(piece.start, piece.end);
              return piece.kind === "mark" ? <mark key={piece.start}>{said}</mark> : <Fragment key={piece.start}>{said}</Fragment>;
            })}
          </p>
        ))}
        {meant && <div className={`no-print ${styles.meant}`}><CopyButton text={citeCase(judgment, passage)}>{paragraph ? `Copy the citation with paragraph ${paragraph}` : `Copy the citation with page ${page}`}</CopyButton></div>}
      </div>
    </div>
  );
}

/** Goes to a paragraph by its number, or to a page where the judgment has no numbers. */
function GoTo({ passages }: { passages: JudgmentPassage[] }) {
  const id = useId();
  const [value, setValue] = useState("");
  const [problem, setProblem] = useState("");
  const numbered = passages.some(({ paragraph }) => paragraph);
  const known = passages.filter(({ headnote }) => !headnote).map((passage) => (numbered ? passage.paragraph : passage.page) ?? 0);
  const last = Math.max(...known);
  const what = numbered ? "paragraph" : "page";
  const go = (event: FormEvent) => {
    event.preventDefault();
    const wanted = Number(value);
    if (!wanted) return;
    if (!known.includes(wanted)) return setProblem(`There is no ${what} ${wanted} in this text. The last one is ${last}.`);
    setProblem("");
    const address = `${numbered ? "p" : "pg"}${wanted}`;
    forgetWords();
    window.location.hash = address;
    showPassage(document.getElementById(address), true);
  };
  return (
    <form className={styles.goTo} onSubmit={go}>
      <label htmlFor={id}>Go to {what}</label>
      <input id={id} className="input" inputMode="numeric" pattern="[0-9]*" size={4} autoComplete="off" value={value} aria-invalid={!!problem || undefined} aria-describedby={problem ? `${id}-problem` : undefined} onChange={(event) => { setValue(event.target.value.replace(/\D/g, "")); setProblem(""); }} />
      <button type="submit" className="btn btn-small">Go</button>
      <p id={`${id}-problem`} role="status">{problem}</p>
    </form>
  );
}

function Text({ judgment }: { judgment: Judgment }) {
  const { passages, doc_id: id } = judgment;
  const place = useHash();
  const anchor = place.replace(/-note$/, "");
  const words = wordsFor(id, anchor);
  const meant = useMemo(() => findPlace(passages, anchor, words), [passages, anchor, words]);
  const inHeadnote = passages[meant]?.headnote ?? false;
  const [open, setOpen] = useState(inHeadnote);
  const [followed, setFollowed] = useState(place);
  if (place !== followed) {
    setFollowed(place);
    if (inHeadnote) setOpen(true);
  }

  // The browser looked for the paragraph before the text was here, and the quoted words may be in a later one.
  useEffect(() => {
    if (meant >= 0) showPassage(document.querySelector<HTMLElement>("[data-meant]"));
  }, [meant]);

  const seen = new Set<string>();
  const drawn = passages.map((passage, index) => {
    const key = passage.headnote ? `${passage.anchor}-note` : passage.anchor;
    const address = seen.has(key) ? undefined : key;
    seen.add(key);
    return (
      <Passage key={index} id={address ?? `${key}-${index}`} passage={passage} judgment={judgment} meant={index === meant} words={words} newPage={passage.page !== passages[index - 1]?.page} />
    );
  });
  const body = passages.findIndex(({ headnote }) => !headnote);
  const from = body < 0 ? passages.length : body;
  return (
    <>
      <div className={`${styles.bar} stays no-print`}>
        <strong>{partiesOf(judgment.title).join(" v. ")}</strong>
        <GoTo passages={passages} />
      </div>
      {from > 0 && (
        <details className={`plane ${styles.headnote}`} open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
          <summary><h2 className="heading">Headnote</h2><span>A summary by the editors of the law report. It is not part of the judgment, and is not cited as the court&rsquo;s words.</span></summary>
          {open && <div className={styles.text} lang="en-IN">{drawn.slice(0, from)}</div>}
        </details>
      )}
      <section className="plane" aria-labelledby="text-title">
        <h2 id="text-title" className="heading">{judgment.unmarked_headnote ? "Headnote and judgment" : "Judgment"}</h2>
        {judgment.unmarked_headnote && <p className={styles.small}>The law report puts a summary by its editors before the judgment. Where it ends was not recognised in this text, so the beginning may not be the words of the court.</p>}
        <div className={styles.text} lang="en-IN">{drawn.slice(from)}</div>
      </section>
    </>
  );
}

export function JudgmentView({ id }: { id: string }) {
  const { data, error, mutate } = useJudgment(id);
  const { conversation } = useTalk();
  const name = data && partiesOf(data.title).join(" v. ");
  useEffect(() => {
    if (name) document.title = `${name} | Bharat Law`;
  }, [name]);
  const unknown = isStatus(error, 404);
  const place = useHash();
  const missing = data && missingPlace(data.passages, place, wordsFor(id, place));
  return (
    <div className="page">
      <nav className={`${styles.top} no-print`} aria-label="Back">
        <Link className="link" href="/ask">{conversation ? "Back to your question" : "Ask for judgments"}</Link>
      </nav>
      {unknown && (
        <div className="plane">
          <Empty title="This judgment is not in the corpus" action={<Link className="btn btn-primary" href="/ask">Ask for judgments</Link>}>
            The corpus has reported judgments of the Supreme Court from 1950 on, and criminal cases of the Delhi High Court from 2023 to 2025. It was perhaps left out as a second copy.
          </Empty>
        </div>
      )}
      {error && !unknown && <div className="plane"><Problem error={error} retry={() => mutate()} /></div>}
      {!data && !error && <div className="plane"><Loading label="Loading the judgment" /></div>}
      {data && (
        <>
          {missing && <div role="status"><Note>The link leads to {missing}, which was not found in this text. The judgment is shown from its beginning.</Note></div>}
          <Head judgment={data} />
          <Cited anchors={data.cited_sections} />
          <Text judgment={data} />
          <Note>
            A computer read this text from the PDF. Old reports are scans, and letters in them can be wrong, so check the words in the PDF before you quote them. Whether a later
            judgment overruled this one is not checked here.
          </Note>
        </>
      )}
    </div>
  );
}
