"use client";

import { type KeyboardEvent, type PointerEvent, useId, useMemo, useRef, useState } from "react";
import { StackTable } from "../../../_components/StackTable";
import { type At, type Axis, moveOn, nearestTo, placeOn, ticksOf } from "../../../_lib/chart";
import { msText, shareText } from "../../../_lib/study";
import { Mark, type Tone } from "./Mark";
import styles from "./study.module.css";

export type Line = {
  name: string;
  tone: Tone;
  /** Beside the name in the legend. */
  about: string;
  points: { ms: number; found: number; effort: string }[];
};
type Props = { lines: Line[]; time: Axis; share: Axis; floor?: number; chosen?: At; name: string };

/**
 * What a search finds against the time it takes, one line for each index. Pointing at the drawing names the nearest
 * point; for the keyboard it is one stop, in which the arrow keys go from point to point. The table has every figure.
 */
export function Curves({ lines, time, share, floor, chosen, name }: Props) {
  const plot = useRef<HTMLDivElement>(null);
  const id = useId();
  const [at, setAt] = useState<At>(chosen ?? [0, 0]);
  const [shown, setShown] = useState(false);
  const spots = useMemo(() => lines.map(({ points }) => points.map(({ ms, found }) => ({ x: placeOn(time, ms), y: placeOn(share, found) }))), [lines, time, share]);

  const point = (event: PointerEvent) => {
    const box = plot.current!.getBoundingClientRect();
    setAt(nearestTo(spots, { x: ((event.clientX - box.left) / box.width) * 100, y: ((box.bottom - event.clientY) / box.height) * 100 }, box));
    setShown(true);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const next = moveOn(spots, at, event.key);
    if (!next) return;
    event.preventDefault();
    plot.current!.querySelector<HTMLElement>(`[data-at="${next.join("-")}"]`)?.focus();
  };

  const { x, y } = spots[at[0]][at[1]];
  const told = ([line, index]: At) => {
    const { ms, found, effort } = lines[line].points[index];
    return { figures: `${shareText(found)} in ${msText(ms)}`, setting: `${lines[line].name}, ${effort}` };
  };

  return (
    <figure className={styles.curves} aria-labelledby={id}>
      <figcaption id={id} className="sr-only">{name}</figcaption>
      <ul className={styles.legend}>
        {lines.map((line) => <li key={line.name} data-tone={line.tone}><Mark tone={line.tone} line /><span><strong>{line.name}</strong> {line.about}</span></li>)}
      </ul>
      <p className={styles.axis}>Nearest passages found</p>
      <div
        ref={plot}
        className={styles.plot}
        onPointerMove={(event) => event.pointerType === "mouse" && point(event)}
        onPointerDown={(event) => event.pointerType !== "mouse" && point(event)}
        onPointerLeave={(event) => event.pointerType === "mouse" && setShown(false)}
        onKeyDown={onKeyDown}
      >
        {ticksOf(share).map((tick) => <span key={tick} className={styles.across} style={{ bottom: `${placeOn(share, tick)}%` }}><span>{tick}%</span></span>)}
        {ticksOf(time).map((tick) => <span key={tick} className={styles.up} style={{ left: `${placeOn(time, tick)}%` }}><span>{tick}</span></span>)}
        {floor && <span className={styles.floor} style={{ bottom: `${placeOn(share, floor)}%` }}><span>At least {floor}%</span></span>}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {spots.map((line, index) => <polyline key={lines[index].name} data-tone={lines[index].tone} points={line.map((spot) => `${spot.x},${100 - spot.y}`).join(" ")} />)}
        </svg>
        {spots.flatMap((line, index) => line.map((spot, number) => {
          const here = at[0] === index && at[1] === number;
          const { figures, setting } = told([index, number]);
          return (
            <span
              key={`${index}-${number}`}
              role="img"
              aria-label={`${setting}: ${figures}`}
              tabIndex={here ? 0 : -1}
              data-at={`${index}-${number}`}
              data-tone={lines[index].tone}
              data-chosen={chosen?.[0] === index && chosen[1] === number ? "" : undefined}
              data-here={here && shown ? "" : undefined}
              className={styles.point}
              style={{ left: `${spot.x}%`, bottom: `${spot.y}%` }}
              onFocus={() => { setAt([index, number]); setShown(true); }}
              onBlur={() => setShown(false)}
            >
              <Mark tone={lines[index].tone} />
            </span>
          );
        }))}
        {chosen && !shown && <span className={styles.chosen} style={{ right: `${100 - spots[chosen[0]][chosen[1]].x}%`, bottom: `${spots[chosen[0]][chosen[1]].y}%` }} aria-hidden="true">Chosen</span>}
        {shown && (
          <span className={styles.label} style={{ left: `${x}%`, bottom: `${y}%`, transform: `translate(${-x}%, -14px)` }} aria-hidden="true">
            <strong>{told(at).figures}</strong><span>{told(at).setting}</span>
          </span>
        )}
      </div>
      <p className={`${styles.axis} ${styles.below}`}>Milliseconds or less, for 95 of 100 searches</p>
      <details className={styles.all}>
        <summary>All figures of this chart</summary>
        <StackTable
          columns={["Index", { name: "Found", end: true }, { name: "Time", end: true }]}
          rows={lines.flatMap(({ name: index, points }) => points.map(({ ms, found, effort }) => ({ key: `${index}, ${effort}`, cells: [`${index}, ${effort}`, shareText(found), msText(ms)] })))}
        />
      </details>
    </figure>
  );
}
