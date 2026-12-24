"use client";

import { useRouter } from "next/navigation";
import { type KeyboardEvent, type PointerEvent, useEffect, useId, useMemo, useRef, useState } from "react";
import { ACT } from "../_lib/acts";
import { countKinds, type Kind, moveIn, type Opening, openingAt } from "../_lib/facade";
import { rangeText, refText, sectionHref } from "../_lib/sections";
import type { Sign as SignName } from "../_lib/status";
import styles from "./Facade.module.css";
import { Sign } from "./Sign";

/** One bay of the grid, in units of the drawing, and the opening in it. */
const BAY = 13;
const SIDE = 9;
const EDGE = (BAY - SIDE) / 2;
const DRAWN: Kind[] = ["same", "modified", "new", "gone", "unnamed"];

function shape(kind: Kind, x: number, y: number): string {
  const box = `M${x} ${y}h${SIDE}v${SIDE}h${-SIDE}z`;
  const middle = SIDE / 2;
  switch (kind) {
    case "new": return `${box}M${x + middle} ${y + 2.4}v${SIDE - 4.8}M${x + 2.4} ${y + middle}h${SIDE - 4.8}`;
    case "gone": return `M${x + 1} ${y + 1}l${SIDE - 2} ${SIDE - 2}m0 ${2 - SIDE}l${2 - SIDE} ${SIDE - 2}`;
    case "unnamed": return `M${x + middle - 1} ${y + middle}h2`;
    default: return box;
  }
}

/** What became of a section, as its tooltip and a screen reader say it. */
export function fate({ code, kind, others }: Opening): string {
  const old = ACT[code].era === "old";
  if (kind === "unnamed") return "The table does not name this section";
  if (others.length === 0) return old ? "Not carried over" : "New, without a predecessor";
  return `${old ? "Now" : "Was"} ${ACT[others[0].code].spoken} ${rangeText(others, 3)}, ${kind === "same" ? "equivalent" : "modified"}`;
}

type Props = {
  openings: readonly Opening[];
  /** Read out: "Sections of the BNS". */
  name: string;
  /** Sections that match what was typed; the others step back. */
  lit?: ReadonlySet<string> | null;
  /** Counterparts of the section that is pointed at on the façade beside this one. */
  answering?: readonly string[];
  onPoint?: (opening: Opening | null) => void;
};

/**
 * An Act as the sun-screen of a façade: an opening for every section, in their order. Pointing at one names it, and
 * pressing it opens the section. For the keyboard it is one list, in which the arrow keys move along the grid.
 */
export function Facade({ openings, name, lit = null, answering, onPoint }: Props) {
  const router = useRouter();
  const place = useRef<HTMLDivElement>(null);
  const [columns, setColumns] = useState(0);
  const [at, setAt] = useState<number | null>(null);
  const id = useId();

  // Bays keep about the same size on every screen; the wall gets wider or higher.
  useEffect(() => {
    const element = place.current;
    if (!element) return;
    const observer = new ResizeObserver(([{ contentRect }]) => setColumns(Math.max(8, Math.round(contentRect.width / 13.5))));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const lines = columns ? Math.ceil(openings.length / columns) : 0;
  const drawn = useMemo(() => {
    if (!columns) return [];
    return DRAWN.flatMap((kind) => [true, false].map((bright) => {
      const path = openings.map((opening, index) => {
        if (opening.kind !== kind || (!lit || lit.has(opening.section)) !== bright) return "";
        return shape(kind, (index % columns) * BAY + EDGE, Math.floor(index / columns) * BAY + EDGE);
      }).join("");
      return { kind, bright, path };
    })).filter(({ path }) => path);
  }, [openings, columns, lit]);

  const point = (index: number | null) => {
    if (index === at) return;
    setAt(index);
    onPoint?.(index === null ? null : openings[index]);
  };
  const open = (index: number | null) => index !== null && router.push(sectionHref(openings[index]));
  const find = (event: PointerEvent | React.MouseEvent) => {
    const box = place.current!.getBoundingClientRect();
    return openingAt(openings.length, columns, (event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
  };
  // A finger covers what it points at, so the first tap names the section and the second one opens it.
  const touched = useRef<number | null>(null);
  const onPointerDown = (event: PointerEvent) => { touched.current = event.pointerType === "mouse" ? null : at ?? -1; };
  const onClick = (event: React.MouseEvent) => {
    const index = find(event);
    if (touched.current !== null && touched.current !== index) point(index);
    else open(index);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      return open(at);
    }
    const next = moveIn(openings.length, columns, at ?? -1, event.key);
    if (next === null) return;
    event.preventDefault();
    point(at === null ? 0 : next);
  };

  const active = at === null ? null : openings[at];
  const answers = answering?.map((section) => openings.findIndex((opening) => opening.section === section)).filter((index) => index >= 0) ?? [];
  const bayOf = (index: number) => ({ column: index % columns, line: Math.floor(index / columns) });
  const labelAt = (index: number) => {
    const { column, line } = bayOf(index);
    const x = ((column + 0.5) / columns) * 100;
    return { left: `${x}%`, bottom: `${(1 - line / lines) * 100}%`, transform: `translate(${-x}%, -7px)` };
  };

  return (
    <div
      ref={place}
      className={styles.facade}
      role="listbox"
      tabIndex={0}
      aria-label={name}
      aria-activedescendant={active ? `${id}-active` : undefined}
      style={columns ? { aspectRatio: `${columns} / ${lines}` } : undefined}
      onPointerMove={(event) => event.pointerType === "mouse" && point(find(event))}
      onPointerDown={onPointerDown}
      onPointerLeave={(event) => event.pointerType === "mouse" && point(null)}
      onClick={onClick}
      onKeyDown={onKeyDown}
      onFocus={(event) => at === null && event.currentTarget.matches(":focus-visible") && point(0)}
      onBlur={() => point(null)}
    >
      {columns > 0 && (
        <svg viewBox={`0 0 ${columns * BAY} ${lines * BAY}`} aria-hidden="true">
          {drawn.map(({ kind, bright, path }) => <path key={`${kind}${bright}`} d={path} className={styles[kind]} data-dim={bright ? undefined : ""} />)}
          {[...answers, ...(at === null ? [] : [at])].map((index) => {
            const { column, line } = bayOf(index);
            return <rect key={index} className={styles.at} x={column * BAY - 1} y={line * BAY - 1} width={BAY + 2} height={BAY + 2} />;
          })}
        </svg>
      )}
      {active && (
        <span id={`${id}-active`} role="option" aria-selected="true" aria-posinset={at! + 1} aria-setsize={openings.length} className={styles.label} style={labelAt(at!)}>
          <strong>{refText(active)}</strong> {active.heading}
          <span>{fate(active)}</span>
        </span>
      )}
      {!active && answers.length > 0 && (
        <span className={styles.label} style={labelAt(answers[0])} aria-hidden="true"><strong>{answers.map((index) => openings[index].section).slice(0, 4).join(", ")}{answers.length > 4 && ` and ${answers.length - 4} more`}</strong></span>
      )}
    </div>
  );
}

const LEGEND: Record<Kind, { sign: SignName; old: string; new: string }> = {
  same: { sign: "frame", old: "equivalent", new: "equivalent" },
  modified: { sign: "square", old: "modified", new: "modified" },
  new: { sign: "added", old: "new", new: "new" },
  gone: { sign: "gone", old: "not carried over", new: "not carried over" },
  unnamed: { sign: "open", old: "not in the table", new: "not in the table" },
};

/** What the openings mean, with how many there are of each. */
export function Legend({ openings }: { openings: readonly Opening[] }) {
  const counts = countKinds(openings);
  return (
    <ul className={styles.legend}>
      {DRAWN.filter((kind) => counts[kind] > 0).map((kind) => (
        <li key={kind}>{kind === "unnamed" ? <i aria-hidden="true" /> : <Sign name={LEGEND[kind].sign} />}<span>{counts[kind].toLocaleString("en-IN")} {LEGEND[kind].new}</span></li>
      ))}
    </ul>
  );
}
