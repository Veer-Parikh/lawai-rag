"use client";

import { useSearchParams } from "next/navigation";
import { type KeyboardEvent, useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CrosswalkRow, Relation } from "../../api";
import { setAddress } from "../../_lib/address";
import { ACT, type Code, type Pair, pairOf, PAIRS, toCode } from "../../_lib/acts";
import { useActs, useCrosswalk } from "../../_lib/data";
import { longDate } from "../../_lib/dates";
import { baseSection, compareSections, crosswalkEntries, type Entry, entryMatches, parseSection, type SectionRef } from "../../_lib/sections";
import { RELATION } from "../../_lib/status";
import { countKinds, facadeOf, type Opening } from "../../_lib/facade";
import { Empty, Loading, Problem } from "../../_components/basics";
import { Facade, Legend } from "../../_components/Facade";
import styles from "./codes.module.css";
import { EntryRow } from "./EntryRow";

type Item = Entry<CrosswalkRow>;

const RELATIONS: Relation[] = ["equivalent", "modified", "omitted", "new"];

const codeOf = ({ old, fresh }: Item): Code => (old[0] ?? fresh[0]).code;
const pairName = (pair: Pair) => `${ACT[pair.old].spoken} to ${ACT[pair.new].spoken}`;

/** The service names its source as "Publisher (address)"; the address becomes a link. */
function SourceNote({ note }: { note: string }) {
  const [before, url, after] = note.split(/\s*\((https?:\/\/[^)\s]+)\)/);
  if (!url) return note;
  return <>{before}, <a href={url} target="_blank" rel="noreferrer">see the table</a>{after}</>;
}

function bySide(entries: Item[], side: "old" | "fresh"): Item[] {
  const place = (entry: Item) => entry[side][0]?.section;
  return [...entries].sort((a, b) => {
    const [x, y] = [place(a), place(b)];
    return x && y ? compareSections(x, y) : Number(!x) - Number(!y);
  });
}

const sectionsOf = (refs: SectionRef[]) => refs.map(({ section }) => baseSection(section));

/** One Act of the pair as a wall of openings, with its name and what the openings mean. */
function Wall({ code, openings, lit, answering, onPoint }: { code: Code; openings: Opening[]; lit: ReadonlySet<string> | null; answering: string[]; onPoint: (opening: Opening | null) => void }) {
  const { data: acts } = useActs();
  const act = acts?.find((item) => item.code === code);
  const old = ACT[code].era === "old";
  const named = openings.length - countKinds(openings).unnamed;
  return (
    <section className={`${styles.wall} ${old ? "boards" : ""}`} data-old={old || undefined} aria-label={ACT[code].title}>
      <div className={styles.wallHead}>
        <h2>{code}</h2>
        <p>
          {ACT[code].title}
          <span>{act && (old ? act.repealed_on && `Repealed on ${longDate(act.repealed_on)}` : `In force since ${longDate(act.in_force_from)}`)}</span>
        </p>
      </div>
      <p className={styles.count}>{named.toLocaleString("en-IN")} sections in the table{lit && `, ${lit.size.toLocaleString("en-IN")} lit`}</p>
      <Legend openings={openings} />
      <Facade openings={openings} name={`Sections of the ${ACT[code].spoken}. Arrow keys move, Enter opens.`} lit={lit} answering={answering} onPoint={onPoint} />
    </section>
  );
}

export function Codes() {
  const params = useSearchParams();
  const { data, error, mutate } = useCrosswalk();
  const entries = useMemo(() => (data ? crosswalkEntries(data.rows) : []), [data]);

  const linked = toCode(params.get("code"));
  const open = params.get("row");
  const pair = useMemo(() => {
    const opened = open ? entries.find((entry) => entry.id === open) : null;
    return pairOf(toCode(params.get("act")) ?? (opened ? codeOf(opened) : linked) ?? "IPC");
  }, [params, entries, open, linked]);

  // The words of the filter stay out of the address (rule R5); a section that a link asked for starts it.
  const [text, setText] = useState(() => (linked && params.get("section") ? `${linked} ${params.get("section")}` : ""));
  const [relation, setRelation] = useState<Relation | "all">("all");
  const [unchecked, setUnchecked] = useState(false);
  const [order, setOrder] = useState<"old" | "fresh">(linked && ACT[linked].era === "new" ? "fresh" : "old");
  const typed = useDeferredValue(text);

  const { inPair, counts, relations, visible } = useMemo(() => {
    const query = parseSection(typed);
    const matching = typed.trim() ? entries.filter((entry) => entryMatches(entry, query)) : entries;
    const here = (entry: Item) => pairOf(codeOf(entry)) === pair;
    const found = matching.filter(here);
    const shown = found.filter((entry) => (relation === "all" || entry.rows[0].relation === relation) && (!unchecked || entry.rows.some((row) => !row.verified)));
    return {
      inPair: entries.filter(here),
      counts: new Map(PAIRS.map((other) => [other, matching.filter((entry) => pairOf(codeOf(entry)) === other).length])),
      relations: new Map(RELATIONS.map((kind) => [kind, found.filter((entry) => entry.rows[0].relation === kind).length])),
      visible: bySide(shown, order),
    };
  }, [entries, typed, pair, relation, unchecked, order]);
  const filtered = visible.length < inPair.length;
  const walls = useMemo(() => (data ? { old: facadeOf(data.rows, pair.old), fresh: facadeOf(data.rows, pair.new) } : null), [data, pair]);
  const lit = useMemo(() => {
    if (!filtered) return { old: null, fresh: null };
    return { old: new Set(visible.flatMap((entry) => sectionsOf(entry.old))), fresh: new Set(visible.flatMap((entry) => sectionsOf(entry.fresh))) };
  }, [filtered, visible]);
  const [pointed, setPointed] = useState<Opening | null>(null);
  const answersIn = (code: Code) => (pointed && pointed.code !== code ? sectionsOf(pointed.others.filter((ref) => ref.code === code)) : []);

  // A row that opens below another one closes that one. The row under the pointer must not jump away from it.
  const anchor = useRef<{ id: string; top: number } | null>(null);
  const toggle = useCallback((id: string, isOpen: boolean) => {
    anchor.current = { id, top: document.getElementById(id)?.getBoundingClientRect().top ?? 0 };
    setAddress({ row: isOpen ? null : id }, "replace");
  }, []);
  useLayoutEffect(() => {
    if (!anchor.current) return;
    const { id, top } = anchor.current;
    anchor.current = null;
    const now = document.getElementById(id)?.getBoundingClientRect().top;
    if (now !== undefined) window.scrollBy(0, now - top);
  }, [open]);

  const arrived = useRef(false);
  useEffect(() => {
    if (arrived.current || entries.length === 0) return;
    arrived.current = true;
    if (open) document.getElementById(open)?.scrollIntoView({ block: "start" });
  }, [entries, open]);

  const onKeyDown = (event: KeyboardEvent<HTMLOListElement>) => {
    const row = (event.target as HTMLElement).closest<HTMLElement>("[data-row]");
    if (!row || (event.key !== "ArrowDown" && event.key !== "ArrowUp")) return;
    const item = row.closest("li");
    const next = event.key === "ArrowDown" ? item?.nextElementSibling : item?.previousElementSibling;
    const target = next?.querySelector<HTMLElement>("[data-row]");
    if (!target) return;
    event.preventDefault();
    target.focus();
  };

  if (error && !data) return <div className="plane"><Problem error={error} retry={() => mutate()} /></div>;
  if (!data || !walls) return <div className={`plane ${styles.loading}`}><Loading label="Loading the codes" /></div>;

  const checked = data.verified === 0
    ? `None of the ${data.total.toLocaleString("en-IN")} pairs has been checked against the Gazette yet.`
    : `${data.verified.toLocaleString("en-IN")} of the ${data.total.toLocaleString("en-IN")} pairs have been checked against the Gazette.`;

  return (
    <>
      <header className={styles.head}>
        <h1 className="title">The old codes and the new</h1>
        <div className={styles.search}>
          <label className="sr-only" htmlFor="codes-filter">Filter by section or words</label>
          <input id="codes-filter" className="input" type="search" placeholder="Light up 302, BNS 103 or murder" value={text} onChange={(event) => setText(event.target.value)} />
        </div>
        <div className={styles.tabs} role="group" aria-label="Codes">
          {PAIRS.map((other) => (
            <button key={other.old} type="button" data-domain={other.domain} aria-pressed={other === pair} onClick={() => { setPointed(null); setAddress({ act: other.old, row: null, code: null, section: null }, "replace"); }}>
              <strong>{other.subject}</strong><span>{pairName(other)}</span>{typed.trim() && <small>{counts.get(other)?.toLocaleString("en-IN")} found</small>}
            </button>
          ))}
        </div>
      </header>

      <div className={styles.walls} data-domain={pair.domain}>
        <Wall key={pair.old} code={pair.old} openings={walls.old} lit={lit.old} answering={answersIn(pair.old)} onPoint={setPointed} />
        <Wall key={pair.new} code={pair.new} openings={walls.fresh} lit={lit.fresh} answering={answersIn(pair.new)} onPoint={setPointed} />
      </div>

      <section className="plane" data-domain={pair.domain} aria-labelledby="pairs-title">
      <div className="section-head"><h2 id="pairs-title">What became what</h2></div>
      <p className={styles.source}>{checked} <SourceNote note={data.note} /></p>
      <div className={styles.filters}>
        <div className="choices" role="group" aria-label="What changed">
          <button type="button" aria-pressed={relation === "all"} onClick={() => setRelation("all")}>All</button>
          {RELATIONS.map((kind) => (
            <button key={kind} type="button" aria-pressed={relation === kind} disabled={!relations.get(kind) && relation !== kind} onClick={() => setRelation(kind)}>
              {RELATION[kind].label} <span className={styles.count}>{relations.get(kind)}</span>
            </button>
          ))}
        </div>
        <label className={styles.toggle}>
          <input type="checkbox" checked={unchecked} onChange={(event) => setUnchecked(event.target.checked)} /> Only what nobody has checked
        </label>
      </div>

      <div className={`${styles.columns} stays`}>
        {(["old", "fresh"] as const).map((side) => (
          <button key={side} type="button" aria-pressed={order === side} onClick={() => setOrder(side)} title={`Put in the order of the ${ACT[pair[side === "old" ? "old" : "new"]].spoken}`}>
            {ACT[pair[side === "old" ? "old" : "new"]].spoken}
          </button>
        ))}
        <span>Subject</span><span>Change</span><span>Checked</span>
      </div>
      {visible.length > 0 ? (
        <ol className={styles.list} onKeyDown={onKeyDown}>
          {visible.map((entry) => <EntryRow key={entry.id} entry={entry} open={entry.id === open} onToggle={toggle} />)}
        </ol>
      ) : (
        <Empty
          title="Nothing matches here"
          action={
            <>
              {PAIRS.filter((other) => other !== pair && counts.get(other)).map((other) => (
                <button key={other.old} type="button" className="btn" onClick={() => setAddress({ act: other.old, row: null, code: null, section: null }, "replace")}>
                  {counts.get(other)} in {pairName(other)}
                </button>
              ))}
              <button type="button" className="link" onClick={() => { setText(""); setRelation("all"); setUnchecked(false); }}>Clear the filter</button>
            </>
          }
        >
          The table does not name every section. A section that is missing here was not necessarily dropped.
        </Empty>
      )}
      </section>
    </>
  );
}
