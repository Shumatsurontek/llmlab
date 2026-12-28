import type { Point } from "./curves";

export const lowest = (checks: Point[]) => checks.reduce((best, check) => (check[1] < best[1] ? check : best));

/** The steps on this disk: the best one, once there was a check, and the last one, to go on from. This Mac also
 *  saves steps between two checks. */
export function savedSteps(checks: Point[], last: { step: number; bytes?: number; kept_bytes?: number }): { step: number; bytes: number }[] {
  const done = checks.filter(([step]) => step <= last.step);
  const [all, kept] = [last.bytes ?? 0, last.kept_bytes ?? 0];
  const best = done.length > 0 ? lowest(done)[0] : null;
  if (best === null || best === last.step) return [{ step: last.step, bytes: all }];
  return [{ step: best, bytes: kept }, { step: last.step, bytes: all - kept }];
}
