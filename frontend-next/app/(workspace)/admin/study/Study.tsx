import type { CSSProperties, ReactNode } from "react";
import { Tag } from "../../../_components/basics";
import { StackTable } from "../../../_components/StackTable";
import { type Copy, type Curve, msText, shareText, type Study as Figures, type Way } from "../../../_lib/study";
import admin from "../admin.module.css";
import { Curves } from "./Curves";
import { Mark } from "./Mark";
import styles from "./study.module.css";

/** The least share that the study accepted (ADR-0016). */
const FLOOR = 95;

const whole = (value: number) => Math.round(value).toLocaleString("en-IN");
const inTime = ({ found, ms }: { found: number; ms: number }) => `${shareText(found)} in ${msText(ms)}`;
const best = ({ points }: Curve) => points.at(-1)!;

function Figure({ value, before, children }: { value: string; before?: string; children: string }) {
  return <div><dt>{children}{before && <span>before {before}</span>}</dt><dd>{value}</dd></div>;
}

function Part({ id, title, children, chart, className = "" }: { id: string; title: string; children: ReactNode; chart?: ReactNode; className?: string }) {
  return (
    <section className={`plane ${chart ? styles.beside : ""} ${className}`} aria-labelledby={id}>
      <div className={styles.text}>
        <h2 id={id}>{title}</h2>
        {children}
      </div>
      {chart}
    </section>
  );
}

const COPY: Record<Copy["kind"], string> = { none: "Originals, 32 bits", int8: "8 bits", turbo4: "4 bits, chosen", binary2: "2 bits", binary: "1 bit" };

function Copies({ copies }: { copies: Copy[] }) {
  return (
    <table className={`table ${styles.copies}`} role="table">
      <thead role="rowgroup">
        <tr role="row">
          <th role="columnheader" scope="col">Each number has</th>
          <th role="columnheader" scope="col" className="end">Memory</th>
          <th role="columnheader" scope="col" className="end"><Mark tone="lead" empty /> Alone</th>
          <th aria-hidden="true" />
          <th role="columnheader" scope="col" className="end"><Mark tone="lead" /> Checked</th>
        </tr>
      </thead>
      <tbody role="rowgroup">
        {copies.map(({ kind, memory, alone, again }) => (
          <tr key={kind} role="row" data-chosen={kind === "turbo4" ? "" : undefined}>
            <th role="rowheader" scope="row">{COPY[kind]}</th>
            <td role="cell" className="end">{whole(memory)} MB</td>
            <td role="cell" className="end">{alone === null ? <span className="sr-only">Does not apply</span> : shareText(alone)}</td>
            <td aria-hidden="true" className={styles.track}>
              <div>
                {alone !== null && <><i style={{ left: `${alone}%`, right: `${100 - again}%` }} /><span style={{ left: `${alone}%` }}><Mark tone="lead" empty /></span></>}
                <span style={{ left: `${again}%` }}><Mark tone="lead" /></span>
              </div>
            </td>
            <td role="cell" className="end">{shareText(again)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Graphs({ graphs }: { graphs: Figures["graphs"] }) {
  const all = graphs.flat().map(({ found }) => found);
  const [least, most] = [Math.min(...all), Math.max(...all)];
  return (
    <table className={styles.graphs}>
      <thead>
        <tr><th scope="col">Links</th>{graphs[0].map(({ care }) => <th key={care} scope="col">{care} looked at</th>)}</tr>
      </thead>
      <tbody>
        {graphs.map((row) => (
          <tr key={row[0].links}>
            <th scope="row">{row[0].links}</th>
            {row.map(({ links, care, found, seconds }) => (
              <td key={care} style={{ "--depth": `${Math.round(6 + ((found - least) / (most - least)) * 34)}%` } as CSSProperties}>
                <strong>{shareText(found)}</strong><span>{whole(seconds)} s{links === 32 && care === 256 && ", chosen"}</span>
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const FILTER: Record<string, string> = {
  act: "Only the BNS", statutes: "Only Acts", cites_302: "Only judgments that cite IPC 302", judgments: "Only judgments", in_force: "Only law in force on a date",
};
/** Fewer results than the 50 that were asked for are worth a word. */
const wayText = (way: Way) => <>{inTime(way)}{way.returned < 49.5 && <small>{whole(way.returned)} of 50 results</small>}</>;

export function Study({ study }: { study: Figures }) {
  const { passages, sample, before, chosen, live, curves, copies, graphs, families, filters } = study;
  const enough = curves.before.points.find(({ found }) => found >= FLOOR);
  const more = best(curves.chosen);
  const hard = filters.find(({ kind }) => kind === "cites_302")!;
  const along = (curve: Curve, effort: (value: number) => string) => curve.points.map((point) => ({ ms: point.ms, found: point.found, effort: effort(point.effort) }));
  const candidates = (value: number) => `${value} candidates`;
  const cells = (value: number) => `${value} of 1,024 cells`;
  return (
    <>
      <dl className={`plane ${admin.figures} ${styles.figures}`}>
        <Figure value={shareText(chosen.found)} before={shareText(before.found)}>of the nearest passages are found</Figure>
        <Figure value={`${whole(curves.chosen.memory)} MB`} before={`${whole(curves.before.memory)} MB`}>of memory are read by a search</Figure>
        <Figure value={msText(chosen.ms)} before={msText(before.ms)}>or less for 95 of 100 searches</Figure>
        <Figure value={`${whole(curves.chosen.build! / 60)} min`}>to build the index on this laptop</Figure>
      </dl>

      <Part
        id="chosen-title"
        title="What was chosen"
        chart={(
          <div className={styles.side}>
            <StackTable
              columns={["Setting", "Before", "Chosen"]}
              rows={[
                { key: "m", cells: [<>Links of each passage <code>m</code></>, "16", <strong key="m">32</strong>] },
                { key: "ef_construct", cells: [<>Looked at for its links <code>ef_construct</code></>, "128", <strong key="ef">256</strong>] },
                { key: "hnsw_ef", cells: [<>Candidates of a search <code>hnsw_ef</code></>, String(before.effort), <strong key="hnsw">{chosen.effort}</strong>] },
                { key: "quantization", cells: [<>Read in memory <code>quantization</code></>, "The originals", <strong key="copy">Copies with 4 bits a number</strong>] },
                { key: "rescore", cells: [<>Read from the disk <code>rescore</code></>, "Nothing more", <strong key="again">The originals of the 100 best</strong>] },
              ]}
            />
          </div>
        )}
      >
        <p>A search does not compare a question with all {whole(passages)} passages. It goes from passage to passage along links and keeps the best as candidates, so it can miss some of the nearest.</p>
        <p>The study counted how many of the ten nearest it finds. Of the indexes that find at least {FLOOR}%, it chose the one that needs the least memory.</p>
        <p>The share holds for questions ({shareText(chosen.questions)}), for sentences from the corpus ({shareText(chosen.sentences)}) and among the Acts ({shareText(chosen.acts)}).</p>
        <p className={styles.state}>
          {live
            ? <Tag sign="full">Measured again on the index in use: {inTime(live)}</Tag>
            : <Tag sign="open">The figures are from an index that was built with all passages for the study. The one in use has not been measured with these settings yet.</Tag>}
        </p>
        {live && live.parts > 1 && live.found > chosen.found && (
          <p>The index in use is in {live.parts} parts, and each of them is searched with {live.effort} candidates. So it finds more than the one of the study, which is in one piece, and takes longer.</p>
        )}
      </Part>

      <Part
        id="effort-title"
        title="More effort finds more, and takes longer"
        chart={(
          <Curves
            name="Share of the nearest passages found against the time of a search, all passages"
            time={{ min: 0, max: 14, step: 2 }}
            share={{ min: 75, max: 100, step: 5 }}
            floor={FLOOR}
            chosen={[0, curves.chosen.points.findIndex(({ effort }) => effort === chosen.effort)]}
            lines={[
              { name: "Copies with 4 bits", tone: "lead", about: `${whole(curves.chosen.memory)} MB`, points: along(curves.chosen, candidates) },
              { name: "Copies with 8 bits", tone: "plain", about: `${whole(curves.bytes.memory)} MB`, points: along(curves.bytes, candidates) },
              { name: "As it was", tone: "quiet", about: `${whole(curves.before.memory)} MB`, points: along(curves.before, candidates) },
            ]}
          />
        )}
      >
        <p>The more candidates a search keeps, the more it finds. The index as it was found {shareText(before.found)}{enough && ` and would have needed ${enough.effort} candidates to pass ${FLOOR}%, in ${msText(enough.ms)}`}.</p>
        <p>Both kinds of copies pass with {chosen.effort}. Those with 4 bits need {whole(curves.chosen.memory)} MB and those with 8 bits {whole(curves.bytes.memory)} MB, and that decided it. The times of the 8-bit copies are too high: the computer had other work while they were measured.</p>
        <p>With {more.effort} candidates the chosen index finds {inTime(more)}. That needs no new index, only this setting:</p>
        <code className={styles.setting}>BL_RETRIEVAL__HNSW_EF={more.effort}</code>
      </Part>

      <div className={styles.pair}>
        <Part id="copies-title" title="Short copies, checked again">
          <p>A passage stands in the index as 384 numbers. A search reads short copies of them in memory, then compares the best candidates with the originals.</p>
          <p>With 4 bits a number, this check wins back what the copies lose. With 2 bits or 1, too many of the nearest passages are never among the candidates.</p>
          <Copies copies={copies} />
          <p className={styles.small}>{whole(sample)} passages, 32 links, 256 candidates.</p>
        </Part>
        <Part id="graphs-title" title="More links, chosen with more care">
          <p>Each passage is linked to near ones. The more links it has, and the more passages were looked at to choose them, the more a search finds.</p>
          <p>Building takes longer in return, but that happens when documents are added and not with every question.</p>
          <Graphs graphs={graphs} />
          <p className={styles.small}>{whole(sample)} passages, originals only, 128 candidates. Share found, and seconds to build.</p>
        </Part>
      </div>

      <Part
        id="families-title"
        title="Other kinds of index"
        chart={(
          <Curves
            name="Share of the nearest passages found against the time of a search, three kinds of index"
            time={{ min: 0, max: 3.5, step: 0.5 }}
            share={{ min: 50, max: 100, step: 10 }}
            lines={[
              { name: "Links", tone: "lead", about: `${whole(families.graph.memory)} MB`, points: along(families.graph, candidates) },
              { name: "Cells", tone: "plain", about: `${whole(families.cells.memory)} MB`, points: along(families.cells, cells) },
              { name: "Cells with short codes", tone: "quiet", about: `${whole(families.codes.memory)} MB`, points: along(families.codes, cells) },
            ]}
          />
        )}
      >
        <p>Cells put similar passages together, and a search looks through the few cells that are nearest to the question. They are built in {whole(families.cells.build!)} seconds instead of {whole(families.graph.build!)}, but find {shareText(best(families.cells).found)} at best, where links find {shareText(best(families.graph).found)}.</p>
        <p>To compare a question with every one of {whole(sample)} passages takes {msText(families.all.ms)}, and about {Math.round(passages / sample)} times that for all of ours.</p>
        <p className={styles.small}>Measured with the library FAISS, {whole(sample)} passages, ten results. Its times are without the request to a service, so they cannot be compared with the others on this page.</p>
      </Part>

      <Part id="filters-title" title="What a filter does to a search">
        <p>A filter that keeps very little or nearly everything does no harm. The hard case keeps one passage in ten: most links lead to passages that do not fit.</p>
        <p>The service filters while it searches. To look further, past the passages that do not fit, finds nearly all in the hard case, but takes {msText(hard.acorn.ms)}. To filter the results afterwards works only if nearly everything fits.</p>
        <StackTable
          columns={["Filter", { name: "Passages that fit", end: true }, { name: "While searching, in use", end: true }, { name: "Looking further", end: true }, { name: "Afterwards", end: true }]}
          rows={filters.map(({ kind, kept, share, during, acorn, after }) => ({
            key: kind,
            cells: [FILTER[kind] ?? kind, <>{whole(kept)}<small>{shareText(share)}</small></>, <strong key="during">{wayText(during)}</strong>, wayText(acorn), wayText(after)],
          }))}
        />
      </Part>

      <Part id="reach-title" title="How far these figures reach">
        <ul className={styles.reach}>
          <li><strong>Found is not answered.</strong> The study compares the index with a search through every passage. Whether the nearest passages answer a question is for the evaluation to measure.</li>
          <li><strong>One point up or down is chance.</strong> There were 500 searches: half with questions that people ask, half with sentences from the corpus.</li>
          <li><strong>The times are those of one laptop,</strong> one search after the other.</li>
          <li><strong>The share falls as the corpus grows.</strong> When it has doubled, or its passages are turned into numbers by another model, the study has to be repeated.</li>
        </ul>
        <p className={styles.small}>
          The tables are in <code>reports/ann</code>, the decision with its reasons in <code>docs/decisions/0016-vector-index-configuration.md</code>. The terms are explained in <code>docs/learn/ann.md</code> and <code>docs/learn/quantization.md</code>.
        </p>
      </Part>
    </>
  );
}
