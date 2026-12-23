// The façade of an Act: one opening for each of its sections, in their order, and what became of it.

import { ACT, type Code } from "./acts.ts";
import { baseSection, compareSections, counterparts, type Mapping, newSide, oldSide, type SectionRef } from "./sections.ts";

/** "unnamed" is a number that the table leaves out. That is not the same as a section that was dropped. */
export type Kind = "same" | "modified" | "new" | "gone" | "unnamed";
export type Opening = SectionRef & { kind: Kind; heading: string; others: SectionRef[] };

const KINDS: Kind[] = ["same", "modified", "new", "gone", "unnamed"];

function kindOf(rows: readonly Mapping[]): Kind {
  const relations = new Set(rows.map((row) => row.relation));
  if (relations.size === 1 && relations.has("omitted")) return "gone";
  if (relations.size === 1 && relations.has("new")) return "new";
  // Where one part was changed or added, the section as a whole reads differently.
  return relations.size === 1 && relations.has("equivalent") ? "same" : "modified";
}

export function facadeOf(rows: readonly Mapping[], code: Code): Opening[] {
  const isOld = ACT[code].era === "old";
  const here = isOld ? oldSide : newSide;
  const named = new Map<string, Mapping[]>();
  for (const row of rows) {
    const ref = here(row);
    if (ref?.code !== code) continue;
    const section = baseSection(ref.section);
    const list = named.get(section);
    if (list) list.push(row);
    else named.set(section, [row]);
  }
  if (named.size === 0) return [];
  const last = Math.max(...[...named.keys()].map((section) => Number.parseInt(section, 10)));
  const all = new Set(named.keys());
  for (let number = 1; number <= last; number += 1) all.add(String(number));
  return [...all].sort(compareSections).map((section) => {
    const mine = named.get(section);
    if (!mine) return { code, section, kind: "unnamed", heading: "", others: [] };
    const heading = mine.map((row) => (isOld ? row.from_heading : row.to_heading)).find(Boolean) ?? "";
    return { code, section, kind: kindOf(mine), heading: heading.replace(/\s*\[[^\]]*\]\s*$/, "").trim(), others: counterparts(mine, { code, section })?.sections ?? [] };
  });
}

export const countKinds = (openings: readonly Opening[]): Record<Kind, number> =>
  Object.fromEntries(KINDS.map((kind) => [kind, openings.filter((opening) => opening.kind === kind).length])) as Record<Kind, number>;

/** The opening under a point, with x and y as parts of the width and of the height. */
export function openingAt(count: number, columns: number, x: number, y: number): number | null {
  const lines = Math.ceil(count / columns);
  const [column, line] = [Math.floor(x * columns), Math.floor(y * lines)];
  const index = line * columns + column;
  return column >= 0 && column < columns && line >= 0 && index < count ? index : null;
}

/** Where the arrow keys lead. Up and down stay in their column. */
export function moveIn(count: number, columns: number, from: number, key: string): number | null {
  const to = { ArrowLeft: from - 1, ArrowRight: from + 1, ArrowUp: from - columns, ArrowDown: from + columns, Home: 0, End: count - 1 }[key];
  return to === undefined ? null : to < 0 || to >= count ? from : to;
}
