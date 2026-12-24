import type { Metadata } from "next";
import Link from "next/link";
import { Fragment } from "react";
import { isCode } from "../../../_lib/acts";
import { ACTS_COVERED, COURTS } from "../../../_lib/filters";
import { CopyButton } from "../../../_components/CopyButton";
import { StackTable } from "../../../_components/StackTable";
import styles from "../admin.module.css";

export const metadata: Metadata = { title: "Corpus" };

const OPEN_DATA = "Downloaded from AWS Open Data";
const OTHER_ACTS = ACTS_COVERED.filter(({ code }) => !isCode(code)).map(({ label }) => label);

/** Without numbers: they change with every run, and the dataset cards in docs/data/ have them. */
const SEARCHED = [
  {
    name: "The six codes", what: "IPC, CrPC and Evidence Act, and the BNS, BNSS and BSA that replaced them, with the days on which they came into force and ended.",
    counts: "They are the law. The Gazette decides what has effect.", how: "Saved by hand",
  },
  {
    name: "Other central Acts", what: `${OTHER_ACTS.slice(0, -1).join(", ")} and ${OTHER_ACTS.at(-1)}. For these the days are not known, so no answer says whether one was in force on a given day.`,
    counts: "They are the law, as it read when the copy was saved.", how: "Saved by hand",
  },
  {
    name: "Reports", what: "Law Commission of India, the committee of Parliament that looked at the three new codes, and a handbook that compares old and new sections. Old reports that are pictures without text cannot be searched yet.",
    counts: "They explain the law and decide nothing.", how: "Law Commission downloaded, the others saved by hand",
  },
  { name: COURTS.supreme.name, what: `Reported judgments, ${COURTS.supreme.covers.toLowerCase()}.`, counts: "They interpret the law.", how: OPEN_DATA },
  { name: COURTS.delhi.name, what: `${COURTS.delhi.covers}, that cite a criminal Act.`, counts: "They interpret the law.", how: OPEN_DATA },
];

const STEPS = [
  { title: "List what has to be saved by hand", run: "inbox --checklist", text: "India Code does not allow programs to collect its texts, and the Gazette cannot be searched by one. The list names each PDF that is missing, where it is, and the folder to save it in." },
  { title: "Take in what was saved", run: "inbox", text: "Each PDF is recognised by its name or its first page. What is not recognised stays in the folder and is reported." },
  { title: "Register it, or download the rest", run: "acquire --source t0", text: <>t0 stands for the six codes, t1 for other central Acts, t2 for reports, t3 for the Supreme Court and t4 for High Courts. With <code className={styles.word}>--dry-run</code> it only counts.</> },
  { title: "Read the texts", run: "normalize", text: "A page that is only a picture does not count as read. Its document is marked, and waits for text recognition." },
  { title: "Cut them into passages", run: "chunk", text: "An Act by its sections, a judgment by its paragraphs." },
  { title: "Compute what a search compares", run: "embed --max-minutes 60", text: "The slow step: a laptop does about 20 passages a second. It stops after the hour and goes on the next time." },
  { title: "Put them into the search", run: "index", text: "Needs Qdrant. At the end the index is compared with the documents, and what does not fit is reported." },
].map((step) => ({ ...step, run: `python -I -m bharat_law.ingest.${step.run}` }));

function Command({ text, of }: { text: string; of: string }) {
  return (
    <div className={styles.run}>
      <code>{text.split(" ").map((word, index) => <Fragment key={index}>{index > 0 && " "}<span className={styles.word}>{word}</span></Fragment>)}</code>
      <CopyButton text={text}>Copy<span className="sr-only"> the command: {of}</span></CopyButton>
    </div>
  );
}

export default function CorpusPage() {
  return (
    <>
      <h1>Corpus</h1>
      <section className="plane" aria-labelledby="searched-title">
        <h2 id="searched-title">What is searched</h2>
        <p className={styles.about}>A question finds what is listed here and nothing else. State law and the other High Courts are not part of it.</p>
        <StackTable
          columns={["Source", "What it has", "What it counts for", "How it gets here"]}
          rows={SEARCHED.map(({ name, what, counts, how }) => ({ key: name, cells: [<strong key="name" className={styles.source}>{name}</strong>, what, counts, how] }))}
        />
      </section>
      <section className="plane" aria-labelledby="adding-title">
        <h2 id="adding-title">How a document gets in</h2>
        <p className={styles.about}>
          On the computer that runs the service, in the folder of the project, after <code className="mono">.venv\Scripts\activate</code>. Every step does only what is new, and goes on where it stopped.
        </p>
        <ol className={styles.steps}>
          {STEPS.map(({ title, run, text }) => (
            <li key={title}>
              <div><h3>{title}</h3><p>{text}</p></div>
              <Command text={run} of={title} />
            </li>
          ))}
        </ol>
        <p className={styles.after}>
          After a new copy of an Act, <Link className="link" href="/admin#texts-title">read the Acts again</Link>, so that its pages show the new text. To compare every record with its file:
        </p>
        <Command text="python -I -m bharat_law.ingest.report --check-provenance" of="Compare every record with its file" />
      </section>
    </>
  );
}
