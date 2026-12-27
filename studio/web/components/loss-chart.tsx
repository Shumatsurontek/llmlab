"use client";

import { useEffect, useId, useRef, useState } from "react";
import { bestSoFar, type Curve, type Point } from "@/lib/curves";
import { count, errorOf } from "@/lib/format";

export type Series = { name: string; own: boolean; curve: Curve };
type Mark = { step: number; label: string };
type Kept = { mark?: Mark; saved?: number[]; end?: Mark };

const PAD = { top: 30, right: 150, bottom: 26, left: 28 };
const NARROW = 560;
const NARROW_RIGHT = 76;
const LABEL_GAP = 42;
const MAX_POINTS = 600;
const LEAST_TOP = 1;
const HEADROOM = 1.6;
const HALF_LABEL = 64;
const [ROOM_FOR_FIRST, ROOM_FOR_LAST, STOP_ROOM] = [52, 34, 58];

const thin = (line: Point[]) => {
  const every = Math.max(1, Math.ceil(line.length / MAX_POINTS));
  return line.filter((_, index) => index % every === 0 || index === line.length - 1);
};
const at = (line: Point[], step: number) => line.findLast(([known]) => known <= step);

/** Keeps the end labels apart, and above the axis. */
function apart(places: number[], floor: number): number[] {
  const order = places.map((y, index) => ({ y, index })).sort((a, b) => a.y - b.y);
  order.forEach((entry, index) => { if (index > 0) entry.y = Math.max(entry.y, order[index - 1]!.y + LABEL_GAP); });
  for (let index = order.length - 1, limit = floor; index >= 0; index -= 1, limit = order[index + 1]!.y - LABEL_GAP) order[index]!.y = Math.min(order[index]!.y, limit);
  return order.sort((a, b) => a.index - b.index).map((entry) => entry.y);
}

const unitOf = (top: number) => (top > 4 ? 1 : top > 2 ? 0.5 : top > 1 ? 0.25 : 0.2);
const tickOf = (loss: number, unit: number) => (loss === 0 || unit === 1 ? String(loss) : loss.toFixed(unit === 0.25 ? 2 : 1));

/** The error by step. One version shows studied and unseen examples; several show the unseen ones of each.
 *  The scale follows the unseen examples. `saved` rings the steps on disk, `end` marks where a training stopped before its last step. */
export function LossChart({ series, total, mark, saved = [], end: stopped, free, label, onRead }: Kept & { series: Series[]; total: number; free?: boolean; label: string; onRead?: (step: number | null) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [{ width, height }, setSize] = useState({ width: 800, height: 320 });
  const [read, setRead] = useState<number | null>(null);
  useEffect(() => {
    const own = box.current!;
    const measure = () => setSize({ width: own.clientWidth, height: own.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(own);
    return () => observer.disconnect();
  }, []);
  const plot = useId();
  const point = (step: number | null) => { setRead(step); onRead?.(step); };

  const alone = series.length === 1;
  const shown = series.filter(({ curve }) => curve.steps.length > 0);
  const narrow = width < NARROW;
  const right = narrow ? NARROW_RIGHT : PAD.right;
  const highest = Math.max(0, ...shown.map(({ curve }) => curve.checks[0]?.[1] ?? curve.studied[0]?.[1] ?? 0)) * HEADROOM;
  const top = highest > 0 && highest < LEAST_TOP / 2 ? highest : Math.max(LEAST_TOP, highest);
  const unit = top <= LEAST_TOP / 2 ? 0.1 : unitOf(top);
  const span = Math.max(1, total - 1);
  const x = (step: number) => PAD.left + ((step - 1) / span) * (width - PAD.left - right);
  const y = (loss: number) => PAD.top + (1 - loss / top) * (height - PAD.top - PAD.bottom);
  const path = (line: Point[]) => line.map(([step, loss], index) => `${index ? "L" : "M"}${x(step).toFixed(1)},${y(loss).toFixed(1)}`).join("");

  const end = Math.max(1, ...shown.map(({ curve }) => curve.steps.at(-1)!.step));
  const now = read ?? end;
  const of = narrow ? "" : " examples";
  const ends = shown.flatMap(({ name, own, curve }) => {
    const [unseen, studied] = [at(curve.checks, now), at(curve.studied, now)];
    return [
      ...(unseen ? [{ name: alone ? `on unseen${of}` : name, own, loss: unseen[1] }] : []),
      ...(alone && studied ? [{ name: `on studied${of}`, own: false, loss: studied[1] }] : []),
    ];
  });
  const places = apart(ends.map((entry) => y(Math.min(top, entry.loss))), y(0) - 22);
  const kept = mark && shown[0]?.curve.checks.find(([step]) => step === mark.step);
  const labelled = kept && Math.min(width - HALF_LABEL, Math.max(PAD.left + HALF_LABEL, x(kept[0])));
  const stop = stopped && x(stopped.step);
  const roomToStop = stop !== undefined && (!labelled || stop - labelled > HALF_LABEL + STOP_ROOM);
  const reach = (step: number) => Math.min(end, Math.max(1, Math.round(step)));
  return (
    <div
      ref={box} className="chart" data-free={free} tabIndex={0} role="img" aria-label={`${label} Arrow keys read each step.`}
      onPointerMove={(event) => { const from = event.currentTarget.getBoundingClientRect(); point(reach(1 + ((event.clientX - from.left - PAD.left) / (width - PAD.left - right)) * span)); }}
      onPointerLeave={() => point(null)} onBlur={() => point(null)}
      onKeyDown={(event) => { const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key]; if (by) { event.preventDefault(); point(reach(now + by)); } }}
    >
      <svg width={width} height={height} aria-hidden>
        <text x={0} y={12}>Error{alone ? "" : " on unseen examples"}, lower is better</text>
        <clipPath id={plot}><rect x={PAD.left - 4} y={PAD.top} width={width} height={height} /></clipPath>
        {Array.from({ length: Math.floor(top / unit + 0.001) + 1 }, (_, index) => index * unit).map((loss) => (
          <g key={loss}><line x1={PAD.left} x2={stop ?? width - right} y1={y(loss)} y2={y(loss)} /><text x={0} y={y(loss) + 4}>{tickOf(loss, unit)}</text></g>
        ))}
        {(!labelled || labelled - HALF_LABEL > PAD.left + ROOM_FOR_FIRST) && <text x={PAD.left} y={height - 4}>Step 1</text>}
        {(stop === undefined || x(total) - stop > STOP_ROOM) && (!labelled || labelled + HALF_LABEL < width - right - ROOM_FOR_LAST) && <text x={width - right} y={height - 4} textAnchor="end">{count(total)}</text>}
        {stop !== undefined && (
          <g className="stopped">
            <line x1={stop} x2={stop} y1={PAD.top} y2={y(0)} />
            {roomToStop && <text x={stop} y={height - 4} textAnchor="middle">{narrow ? count(stopped!.step) : `Step ${count(stopped!.step)}`}, {stopped!.label}</text>}
          </g>
        )}
        {kept && (
          <g className="kept">
            <line x1={x(kept[0])} x2={x(kept[0])} y1={y(kept[1])} y2={y(0)} />
            <text x={labelled} y={height - 4} textAnchor="middle">Step {count(kept[0])}, {mark!.label}</text>
          </g>
        )}
        <g clipPath={`url(#${plot})`}>
        {alone && shown.map(({ name, curve }) => <path key={name} className="loss" d={path(thin(curve.studied))} />)}
        {shown.map(({ name, own, curve }) => (
          <path key={name} className="check" data-own={own} d={path(curve.checks)} />
        ))}
        </g>
        {shown.map(({ name, own, curve }) => (
          <g key={name}>{curve.checks.filter(([, loss]) => loss <= top).map(([step, loss]) => <circle key={step} data-own={own} data-saved={saved.includes(step) || undefined} cx={x(step)} cy={y(loss)} r={3} />)}</g>
        ))}
        {kept && (
          <g className="kept">
            <circle cx={x(kept[0])} cy={y(kept[1])} r={6} />
          </g>
        )}
        {read !== null && (
          <>
            <line className="cursor" x1={x(read)} x2={x(read)} y1={PAD.top} y2={y(0)} />
            <text data-own="true" x={Math.max(x(read), 180)} y={PAD.top - 8} textAnchor="middle">Step {count(read)}</text>
          </>
        )}
        {ends.map((entry, index) => (
          <g key={entry.name}>
            <text data-value={entry.own ? "own" : "other"} x={x(end) + 14} y={places[index]}>{errorOf(entry.loss)}</text>
            <text x={x(end) + 14} y={places[index]! + 16}>{entry.name}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export const markOf = (curve: Curve, kept: number | undefined, over?: boolean): Mark | undefined => {
  const best = kept ?? bestSoFar(curve.checks)?.[0];
  return best === undefined ? undefined : { step: best, label: kept !== undefined ? "kept" : over ? "best" : "best so far" };
};
