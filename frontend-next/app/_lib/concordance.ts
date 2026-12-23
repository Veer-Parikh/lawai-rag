// Places of sections on the concordance map: both Acts as rulers, a line for every correspondence.

import type { Entry, Mapping, SectionRef } from "./sections.ts";

export type Line = { id: string; from: number | null; to: number | null };
export type Scale = { last: number; ticks: number[]; place: (ref: SectionRef) => number };

/** 498A stands a little after 498, and before 499. */
export function sectionPlace(section: string): number {
  const [, number, letters] = /^(\d+)\s*([A-Z]*)/i.exec(section) ?? ["", "0", ""];
  const letter = letters ? (letters.toUpperCase().charCodeAt(0) - 64) / 27 : 0;
  return Number(number) + letter;
}

/** From section 1 at the left edge to the last one at the right edge, in percent. */
export function sectionScale(refs: readonly SectionRef[]): Scale {
  const last = Math.max(2, ...refs.map((ref) => Math.floor(sectionPlace(ref.section))));
  const place = (value: number) => ((value - 1) / (last - 1)) * 100;
  const step = last > 250 ? 100 : 50;
  const ticks = [1];
  for (let tick = step; tick < last - step * 0.4; tick += step) ticks.push(tick);
  ticks.push(last);
  return { last, ticks, place: (ref) => Math.min(100, place(sectionPlace(ref.section))) };
}

export function linesOf<Row extends Mapping>(entries: readonly Entry<Row>[], old: Scale, fresh: Scale): Line[] {
  return entries.flatMap(({ id, old: from, fresh: to }): Line[] => {
    if (from.length === 0) return to.map((ref) => ({ id, from: null, to: fresh.place(ref) }));
    if (to.length === 0) return from.map((ref) => ({ id, from: old.place(ref), to: null }));
    // A group is drawn from each of its sections to the nearest end of the other side, not as every pair.
    return from.length >= to.length
      ? from.map((ref, index) => ({ id, from: old.place(ref), to: fresh.place(to[Math.min(to.length - 1, Math.floor((index * to.length) / from.length))]) }))
      : to.map((ref, index) => ({ id, from: old.place(from[Math.min(from.length - 1, Math.floor((index * from.length) / to.length))]), to: fresh.place(ref) }));
  });
}

/** Length of the stub that stands for a section without a counterpart, as a part of the height. */
export const STUB = 0.16;

/** The line closest to a point, with x and y in percent of the map, or null when none is near. */
export function nearestLine(lines: readonly Line[], x: number, y: number, reach: number): Line | null {
  let best: Line | null = null;
  let distance = reach;
  const down = y / 100;
  for (const line of lines) {
    let at: number;
    if (line.from === null || line.to === null) {
      if (line.from === null ? down < 1 - STUB : down > STUB) continue;
      at = (line.from ?? line.to)!;
    } else at = line.from + (line.to - line.from) * down;
    const gap = Math.abs(at - x);
    if (gap < distance) [best, distance] = [line, gap];
  }
  return best;
}
