"use client";

import { useSearchParams } from "next/navigation";
import { type KeyboardEvent, useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CrosswalkRow, Relation } from "../../api";
import { setAddress } from "../../_lib/address";
import { ACT, type Code, type Pair, pairOf, PAIRS, toCode } from "../../_lib/acts";
import { useCrosswalk } from "../../_lib/data";
import { compareSections, crosswalkEntries, type Entry, entryMatches, parseSection } from "../../_lib/sections";
import { RELATION } from "../../_lib/status";
import { Empty, Loading, Problem } from "../../_components/basics";
import { ConcordanceMap } from "./ConcordanceMap";
import { EntryRow } from "./EntryRow";
import styles from "./crosswalk.module.css";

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

export function Crosswalk() {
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
  const shownIds = useMemo(() => (filtered ? new Set(visible.map((entry) => entry.id)) : null), [filtered, visible]);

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

  const show = useCallback((id: string) => {
    setAddress({ row: id }, "replace");
    requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ block: "start" }));
  }, []);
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

  if (error && !data) return <Problem error={error} retry={() => mutate()} />;
  if (!data) return <div className={styles.loading}><Loading label="Loading the crosswalk" /></div>;

  const checked = data.verified === 0
    ? `None of the ${data.total.toLocaleString("en-IN")} pairs has been checked against the Gazette yet.`
    : `${data.verified.toLocaleString("en-IN")} of the ${data.total.toLocaleString("en-IN")} pairs have been checked against the Gazette.`;

  return (
    <>
      <p className="lede">Which section of the new law corresponds to which section of the old one. {checked}</p>
      <p className={styles.source}><SourceNote note={data.note} /></p>

      <div className={styles.controls}>
        <div className={styles.tabs} role="group" aria-label="Acts">
          {PAIRS.map((other) => (
            <button key={other.old} type="button" aria-pressed={other === pair} onClick={() => setAddress({ act: other.old, row: null, code: null, section: null }, "replace")}>
              {pairName(other)} <small>{counts.get(other)?.toLocaleString("en-IN")}</small>
            </button>
          ))}
        </div>
        <div className={styles.search}>
          <label className="sr-only" htmlFor="crosswalk-filter">Filter by section or words</label>
          <input id="crosswalk-filter" className="input" type="search" placeholder="Filter: 302, BNS 103 or murder" value={text} onChange={(event) => setText(event.target.value)} />
        </div>
      </div>

      <ConcordanceMap pair={pair} entries={inPair} shown={shownIds} open={open} onChoose={show} />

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

      <div className={styles.columns}>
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
                <button key={other.old} type="button" className="btn" onClick={() => setAddress({ act: other.old, row: null }, "replace")}>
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
    </>
  );
}
