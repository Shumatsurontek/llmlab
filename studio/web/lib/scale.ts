import type { Curve } from "./curves";

const LEAST_TOP = 1;
const HEADROOM = 1.6;

/** The highest error drawn. It follows the unseen examples, with room to see the error fall towards them: the
 *  studied examples halfway to the first check are always inside. */
export function topOf(curves: Curve[]): number {
  const wanted = curves.map(({ checks, studied }) => {
    const first = checks[0];
    if (!first) return (studied[0]?.[1] ?? 0) * HEADROOM;
    const halfway = studied.findLast(([step]) => step <= first[0] / 2)?.[1] ?? 0;
    return Math.max(first[1] * HEADROOM, halfway);
  });
  const highest = Math.max(0, ...wanted);
  return highest > 0 && highest < LEAST_TOP / 2 ? highest : Math.max(LEAST_TOP, highest);
}

const UNITS = [[4, 1], [2, 0.5], [1, 0.25], [0.5, 0.2], [0.2, 0.1], [0.1, 0.05], [0.04, 0.02], [0.02, 0.01]] as const;
const SMALLEST = 0.005;

/** The errors written beside the drawing, from 0. */
export function ticksOf(top: number): string[] {
  const unit = UNITS.find(([over]) => top > over)?.[1] ?? SMALLEST;
  const digits = unit === 0.25 ? 2 : (String(unit).split(".")[1] ?? "").length;
  return Array.from({ length: Math.floor(top / unit + 0.001) + 1 }, (_, index) => (index === 0 ? "0" : (index * unit).toFixed(digits)));
}
