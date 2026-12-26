import { get } from "./api";
import type { Metric } from "./types";

/** A step and its error. */
export type Point = [number, number];
export type Curve = { steps: Metric[]; studied: Point[]; checks: Point[] };

const SMOOTH_STEPS = 10;
const MIN_CHECKS = 2;
const REAL_GAIN = 0.01;
const CLEARLY_WORSE = 0.1;

export const loadMetrics = async (pipeline: string, loop: number) => (await get<{ metrics: Metric[] }>(`/pipelines/${pipeline}/loops/${loop}/metrics`)).metrics;

/** The error on studied examples is noisy, so each point is the average of the last ten steps. */
export function curveOf(metrics: Metric[]): Curve {
  const last = new Map(metrics.map((metric) => [metric.step, metric]));
  const steps = [...last.values()];
  const studied = steps.map(({ step }, index): Point => {
    const near = steps.slice(Math.max(0, index - SMOOTH_STEPS + 1), index + 1);
    return [step, near.reduce((sum, metric) => sum + metric.loss, 0) / near.length];
  });
  return { steps, studied, checks: steps.flatMap(({ step, validation_loss: loss }): Point[] => (loss === undefined ? [] : [[step, loss]])) };
}

export const lowest = (checks: Point[]) => checks.reduce((best, check) => (check[1] < best[1] ? check : best));
export const bestSoFar = (checks: Point[]) => (checks.length >= MIN_CHECKS ? lowest(checks) : null);

/** How the training goes, read on unseen examples. The rules are in order: the first that is true decides. */
export function headlineOf({ checks, studied }: Curve): string {
  const end = checks.at(-1);
  const now = studied.at(-1);
  if (!end || !now || checks.length < MIN_CHECKS) return "Too early to tell.";
  if (now[1] >= studied[Math.min(SMOOTH_STEPS, studied.length) - 1]![1]) return "It is not learning.";
  const best = lowest(checks);
  const since = checks.length - 1 - checks.indexOf(best);
  const before = Math.min(...checks.slice(0, -1).map(([, loss]) => loss));
  if (end === best) return end[1] <= before * (1 - REAL_GAIN) ? "Still improving." : "Barely improving.";
  if (end[1] >= best[1] * (1 + CLEARLY_WORSE)) return `Getting worse since step ${best[0]}.`;
  return since === 1 ? "No better at the last check." : `No better since step ${best[0]}.`;
}
