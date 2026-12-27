"use client";

import { useRef } from "react";
import { Animal } from "@/components/squirrel";
import { percent } from "@/lib/format";
import { ANIMALS, endsOf } from "@/lib/swarm";
import type { SwarmFact } from "@/lib/types";
import { useWidth } from "@/lib/use-width";

const ROOM_FOR_LABEL = 60;
const [HEIGHT, LEFT, TOP, FOOT, ANIMAL, LEAD, ROW] = [196, 38, 10, 24, 22, 14, 24];

/** What each model still says of the first round, round after round. A short line leads from the end of each one to its animal, in the same colour. */
export function LeftChart({ facts, rounds, only }: { facts: SwarmFact[]; rounds: number; only: number | null }) {
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const ends = endsOf(facts);
  const right = ANIMAL + 8 + LEAD;
  const floor = HEIGHT - FOOT;
  const x = (round: number) => LEFT + (round / (rounds - 1)) * (width - LEFT - right);
  const y = (left: number) => TOP + (1 - left) * (floor - TOP);
  const average = ends.reduce((sum, end) => sum + y(end.left), 0) / Math.max(1, ends.length);
  const tall = (ends.length - 1) * ROW;
  const first = Math.max(ANIMAL / 2, Math.min(average - tall / 2, floor - tall));
  const topOf = (place: number) => first + place * ROW;
  const asideOf = (seat: number) => (only === null ? undefined : seat !== only);
  const step = (width - LEFT - right) / (rounds - 1);
  const every = Math.max(1, Math.ceil(ROOM_FOR_LABEL / Math.max(1, step)));
  const said = facts.map((fact) => `${fact.label}: ${fact.left.map(percent).join(", ")}`).join(". ");
  return (
    <div ref={box} className="walk" style={{ height: HEIGHT }} role="img" aria-label={said}>
      {width > 0 && (
        <>
          <svg width={width} height={HEIGHT} aria-hidden>
            {[0, 0.5, 1].map((left) => <g key={left}><line x1={LEFT} x2={width - right} y1={y(left)} y2={y(left)} /><text x={0} y={y(left) + 4}>{percent(left)}</text></g>)}
            {Array.from({ length: rounds }, (_, round) => round % every === 0 && <text key={round} x={x(round)} y={HEIGHT - 4} textAnchor={round === 0 ? "start" : round === rounds - 1 ? "end" : "middle"}>{round === 0 ? "Round 1" : round + 1}</text>)}
            {facts.map((fact, seat) => (
              <g key={fact.label} data-who={ANIMALS[seat]} data-aside={asideOf(seat)}>
                <path d={fact.left.map((left, round) => `${round ? "L" : "M"}${x(round).toFixed(1)},${y(left).toFixed(1)}`).join("")} />
                {fact.left.map((left, round) => <circle key={round} cx={x(round)} cy={y(left)} r={3} />)}
              </g>
            ))}
            {ends.map((end, place) => <g key={end.seat} data-who={ANIMALS[end.seat]} data-aside={asideOf(end.seat)}><path className="lead" d={`M${x(end.round) + 4},${y(end.left)}L${width - ANIMAL - 4},${topOf(place)}`} /></g>)}
          </svg>
          {ends.map((end, place) => <span key={end.seat} data-aside={asideOf(end.seat)} style={{ left: width - ANIMAL, top: topOf(place) - ANIMAL / 2 }}><Animal name={ANIMALS[end.seat]!} size={ANIMAL} /></span>)}
          {Array.from({ length: Math.max(0, ...facts.map((fact) => fact.left.length)) }, (_, round) => (
            <span key={`reads ${round}`} className="reads" style={{ left: x(round), width: Math.max(1, Math.min(step, width - x(round))) }} data-tip-always data-tip={[`Round ${round + 1}`, ...facts.filter((fact) => fact.left[round] !== undefined).map((fact) => `${fact.label}: ${percent(fact.left[round]!)}`)].join("\n")} />
          ))}
        </>
      )}
    </div>
  );
}
