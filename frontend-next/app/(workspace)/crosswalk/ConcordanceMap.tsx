"use client";

import { type PointerEvent, useMemo, useState } from "react";
import type { CrosswalkRow } from "../../api";
import { ACT, type Pair } from "../../_lib/acts";
import { type Line, linesOf, nearestLine, type Scale, sectionScale, STUB } from "../../_lib/concordance";
import { type Entry, rangeText } from "../../_lib/sections";
import styles from "./map.module.css";

type Props = {
  pair: Pair;
  entries: Entry<CrosswalkRow>[];
  /** The entries that pass the filter; null for all. */
  shown: Set<string> | null;
  open: string | null;
  onChoose: (id: string) => void;
};

/** How near the pointer has to be, in pixels. */
const REACH = 14;

function Ruler({ scale, name, end }: { scale: Scale; name: string; end: "top" | "bottom" }) {
  return (
    <div className={`${styles.ruler} ${styles[end]}`}>
      {scale.ticks.map((tick, index) => (
        <span key={tick} style={{ left: `${((tick - 1) / (scale.last - 1)) * 100}%` }} data-edge={index === 0 ? "start" : index === scale.ticks.length - 1 ? "end" : undefined}>
          {index === 0 && <strong>{name} </strong>}{tick}
        </span>
      ))}
    </div>
  );
}

const ends = ({ from, to }: Line) => ({
  x1: from ?? to!, x2: to ?? from!, y1: from === null ? 100 * (1 - STUB) : 0, y2: to === null ? 100 * STUB : 100,
});

/** Both Acts as rulers with a line for each correspondence: what stayed together, what moved, what is gone and what is new. */
export function ConcordanceMap({ pair, entries, shown, open, onChoose }: Props) {
  const [near, setNear] = useState<string | null>(null);
  const { old, fresh, lines, byId } = useMemo(() => {
    const [old, fresh] = [sectionScale(entries.flatMap((entry) => entry.old)), sectionScale(entries.flatMap((entry) => entry.fresh))];
    return { old, fresh, lines: linesOf(entries, old, fresh), byId: new Map(entries.map((entry) => [entry.id, entry])) };
  }, [entries]);
  const reachable = useMemo(() => (shown ? lines.filter((line) => shown.has(line.id)) : lines), [lines, shown]);

  const drawn = useMemo(
    () =>
      lines.map((line, index) => (
        <line key={index} {...ends(line)} vectorEffect="non-scaling-stroke" className={line.to === null ? styles.gone : line.from === null ? styles.fresh : undefined} data-faint={shown && !shown.has(line.id) ? "" : undefined} />
      )),
    [lines, shown],
  );

  const locate = (event: PointerEvent<HTMLDivElement> | React.MouseEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    return nearestLine(reachable, ((event.clientX - box.left) / box.width) * 100, ((event.clientY - box.top) / box.height) * 100, (REACH / box.width) * 100)?.id ?? null;
  };

  const [oldName, newName] = [ACT[pair.old].spoken, ACT[pair.new].spoken];
  const dropped = entries.filter((entry) => entry.fresh.length === 0).length;
  const added = entries.filter((entry) => entry.old.length === 0).length;
  const pointed = (near && byId.get(near)) || (open && byId.get(open)) || null;
  const marked = [open, near].filter((id, index, all): id is string => !!id && byId.has(id) && all.indexOf(id) === index);

  return (
    <figure className={styles.map}>
      <Ruler scale={old} name={oldName} end="top" />
      <div
        className={styles.field}
        role="img"
        aria-label={`How the ${oldName} was rearranged in the ${newName}. ${dropped} old sections were not carried over, ${added} provisions are new. The list below has every line of this map.`}
        onPointerMove={(event) => setNear(locate(event))}
        onPointerLeave={() => setNear(null)}
        onClick={(event) => {
          const id = locate(event);
          if (id) onChoose(id);
        }}
        data-pointing={near ? "" : undefined}
      >
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <g className={styles.lines} data-filtered={shown ? "" : undefined}>{drawn}</g>
          {marked.map((id) => (
            <g key={id}>
              {lines.filter((line) => line.id === id).map((line, index) => (
                <g key={index}>
                  {id === open && <line {...ends(line)} className={styles.stroke} vectorEffect="non-scaling-stroke" />}
                  <line {...ends(line)} className={styles.core} vectorEffect="non-scaling-stroke" />
                </g>
              ))}
            </g>
          ))}
        </svg>
      </div>
      <Ruler scale={fresh} name={newName} end="bottom" />
      <figcaption>
        {pointed ? (
          <>
            <strong>{pointed.old.length ? `${oldName} ${rangeText(pointed.old)}` : "New"}</strong>
            {pointed.fresh.length ? <> {pointed.old.length ? "became" : "in"} <strong>{newName} {rangeText(pointed.fresh)}</strong></> : " was not carried over"}
            , {(pointed.rows[0].to_heading ?? pointed.rows[0].from_heading)?.replace(/\s*\[[^\]]*\]\s*$/, "")}
          </>
        ) : (
          <>
            Each line joins an old section to the new one. <span className={styles.keyGone}>{dropped} stop short</span>: they were not carried over.{" "}
            <span className={styles.keyNew}>{added} start below</span>: they are new. Choose a line to open it.
          </>
        )}
      </figcaption>
    </figure>
  );
}
