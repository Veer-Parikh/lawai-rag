// Where things stand in a chart, in percent of the drawing, so that it needs no measuring and fits every width.

export type Axis = { min: number; max: number; step: number };
export type Spot = { x: number; y: number };
/** A point: which line, and which of its points. */
export type At = [line: number, point: number];

export const placeOn = ({ min, max }: Axis, value: number) => ((value - min) / (max - min)) * 100;
export const ticksOf = ({ min, max, step }: Axis) => Array.from({ length: Math.round((max - min) / step) + 1 }, (_, index) => Number((min + index * step).toFixed(6)));

/** The point that looks nearest: a chart is wider than it is high, so the distance counts in pixels. */
export function nearestTo(lines: readonly (readonly Spot[])[], { x, y }: Spot, { width, height }: { width: number; height: number }): At {
  const all = lines.flatMap((points, line) => points.map((spot, point) => ({ at: [line, point] as At, far: Math.hypot((spot.x - x) * width, (spot.y - y) * height) })));
  return all.reduce((best, next) => (next.far < best.far ? next : best)).at;
}

/** Left and right go along a line; up and down go to the line before or after it, to the point that is closest there. */
export function moveOn(lines: readonly (readonly { x: number }[])[], [line, point]: At, key: string): At | null {
  const last = lines[line].length - 1;
  const across = (to: number): At => {
    if (!lines[to]) return [line, point];
    const { x } = lines[line][point];
    const far = lines[to].map((spot) => Math.abs(spot.x - x));
    return [to, far.indexOf(Math.min(...far))];
  };
  switch (key) {
    case "ArrowRight": return [line, Math.min(last, point + 1)];
    case "ArrowLeft": return [line, Math.max(0, point - 1)];
    case "ArrowDown": return across(line + 1);
    case "ArrowUp": return across(line - 1);
    case "Home": return [line, 0];
    case "End": return [line, last];
    default: return null;
  }
}
