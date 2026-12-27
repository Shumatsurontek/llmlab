"use client";

import { useEffect, useRef, useState } from "react";
import { isOver, methodOf } from "@/lib/side";
import { count, errorOf } from "@/lib/format";
import type { SideRun } from "@/lib/types";

const SHAPES = [
  (r: number) => <circle r={r} />,
  (r: number) => <rect x={-r * 0.9} y={-r * 0.9} width={r * 1.8} height={r * 1.8} rx={1} />,
  (r: number) => <path d={`M0 ${-r * 1.25}L${r * 1.25} 0L0 ${r * 1.25}L${-r * 1.25} 0Z`} />,
];
/** The shape of a version, from its place in the comparison. It keeps it to the end. */
export const Seat = ({ place }: { place: number }) => <svg className="key-of" data-seat={place} width={14} height={14} viewBox="-7 -7 14 14" aria-hidden>{SHAPES[place]!(4.5)}</svg>;

const PAD = { top: 30, bottom: 26, left: 32 };
const [NARROW, RIGHT, NARROW_RIGHT] = [560, 104, 74];
const LABEL_GAP = 38;
const MOST_LINES = 6;
const UNITS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5];
const MARGIN = 0.02;

/** The error of each version on unseen examples. The scale starts near the lowest value: from 0 the curves would cover each other. */
export function SideChart({ runs, label }: { runs: SideRun[]; label: string }) {
  const box = useRef<HTMLDivElement>(null);
  const [{ width, height }, setSize] = useState({ width: 800, height: 320 });
  const [read, setRead] = useState<number | null>(null);
  useEffect(() => {
    const own = box.current!;
    const watcher = new ResizeObserver(() => setSize({ width: own.clientWidth, height: own.clientHeight }));
    watcher.observe(own);
    return () => watcher.disconnect();
  }, []);
  const total = Math.max(2, ...runs.map((run) => run.total));
  const last = Math.max(1, ...runs.map((run) => run.step));
  const values = runs.flatMap((run) => run.checks.map(([, loss]) => loss));
  const [least, most] = [Math.min(...values), Math.max(...values)];
  const spread = Math.max(most - least, least * MARGIN, 0.01);
  const unit = UNITS.find((one) => spread / one <= MOST_LINES - 1) ?? UNITS.at(-1)!;
  const floor = Math.max(0, Math.floor((least - spread * MARGIN) / unit) * unit);
  const lines = Math.max(1, Math.ceil((most + spread * MARGIN - floor) / unit - 1e-6));
  const top = floor + lines * unit;
  const right = width < NARROW ? NARROW_RIGHT : RIGHT;
  const x = (step: number) => PAD.left + ((step - 1) / (total - 1)) * (width - PAD.left - right);
  const y = (loss: number) => PAD.top + ((top - loss) / (top - floor)) * (height - PAD.top - PAD.bottom);
  const edge = width - right + 10;

  const ends = runs.flatMap((run, place) => {
    const point = run.checks.findLast(([step]) => step <= (read ?? Infinity));
    return point ? [{ run, place, point, at: y(point[1]) }] : [];
  }).sort((a, b) => a.at - b.at);
  ends.forEach((end, index) => { if (index > 0) end.at = Math.max(end.at, ends[index - 1]!.at + LABEL_GAP); });
  for (let index = ends.length - 1, limit = y(floor) - 14; index >= 0; index -= 1) {
    ends[index]!.at = Math.min(ends[index]!.at, limit);
    limit = ends[index]!.at - LABEL_GAP;
  }
  const reach = (step: number) => Math.min(last, Math.max(1, Math.round(step)));
  const said = runs.filter((run) => run.checks.length > 0).map((run) => `${methodOf(run)} ${errorOf(run.checks.at(-1)![1])}`).join(", ");
  return (
    <div
      ref={box} className="chart" tabIndex={0} role="img" aria-label={`${label} Error on unseen examples: ${said}. Arrow keys read each step.`}
      onPointerMove={(event) => setRead(reach(1 + ((event.clientX - event.currentTarget.getBoundingClientRect().left - PAD.left) / (width - PAD.left - right)) * (total - 1)))}
      onPointerLeave={() => setRead(null)} onBlur={() => setRead(null)}
      onKeyDown={(event) => { const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key]; if (by) { event.preventDefault(); setRead(reach((read ?? last) + by)); } }}
    >
      <svg width={width} height={height} aria-hidden>
        <text x={0} y={12}>Error on unseen examples, lower is better</text>
        {Array.from({ length: lines + 1 }, (_, index) => floor + index * unit).map((loss) => (
          <g key={loss}><line x1={PAD.left} x2={width - right} y1={y(loss)} y2={y(loss)} /><text x={0} y={y(loss) + 4}>{loss.toFixed(unit < 0.1 ? 2 : 1)}</text></g>
        ))}
        <text x={PAD.left} y={height - 4}>Step 1</text>
        <text x={width - right} y={height - 4} textAnchor="end">{count(total)}</text>
        {read !== null && (
          <>
            <line className="cursor" x1={x(read)} x2={x(read)} y1={PAD.top} y2={y(floor)} />
            <text data-own="true" x={Math.max(290, x(read))} y={12} textAnchor="middle">Step {count(read)}</text>
          </>
        )}
        {ends.map(({ run, place, point, at }) => {
          const from = x(point[0]) + 7;
          return <path key={run.id} className="lead" data-seat={place} d={`M${from} ${y(point[1])}L${Math.max(from, edge - 22)} ${y(point[1])}L${edge - 6} ${at - 4}`} />;
        })}
        {runs.map((run, place) => (
          <g key={run.id} data-seat={place}>
            <path className="check" d={run.checks.map(([step, loss], index) => `${index ? "L" : "M"}${x(step)} ${y(loss)}`).join("")} />
            {run.checks.map(([step, loss]) => <g key={step} transform={`translate(${x(step)} ${y(loss)})`}>{SHAPES[place]!(3.5)}</g>)}
          </g>
        ))}
        {ends.map(({ run, point, at }) => (
          <g key={run.id}>
            <text data-value="own" x={edge} y={at + 2}>{errorOf(point[1])}</text>
            <text x={edge} y={at + 17}>{methodOf(run)}{isOver(run) && right > NARROW_RIGHT ? `, ${run.status}` : ""}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}
