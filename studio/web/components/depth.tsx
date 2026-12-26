"use client";

import { useRef, useState } from "react";
import { countOf, kindsIn, looksBack, looksIn, type Measured, placeOf, rateOf, REACH } from "@/lib/inside";
import type { InsideBlocks, InsideGroup, InsidePlace, InsideScore, Side } from "@/lib/types";
import { useWidth } from "@/lib/use-width";

export type Spot = { side: Side; blocks: number };
type Scored = Pick<InsidePlace, "blocks" | "scores">;

const PAD = { left: 40, right: 8, top: 26 };
const PLOT = 190;
const BLOCK = 40;
const KEY_WIDTH = 34;
const LEAST_CELL = 2;
const [LETTER, SIGN] = [5.8, 17];
const TRIES = [22, -12, 34, -24];
const LOOKS = 40;
const COLOURS = { knows: "var(--mark)", form: "var(--mark-other)" };

export const colourOf = (look: { knows: boolean }) => (look.knows ? COLOURS.knows : COLOURS.form);
export const labelOf = ({ side, blocks }: Spot, total: number) => (blocks === 0 ? "Kept in no block" : blocks === total ? `Kept in all ${total}` : `Kept in the ${side} ${blocks}`);
const wideOf = (text: string) => [...text].reduce((sum, letter) => sum + (letter.codePointAt(0)! > 0x2000 && letter !== "’" ? SIGN : LETTER), 0);
const sorted = (places: Scored[], side: Side, total: number) => places.map((place) => ({ ...place, at: placeOf(side, place.blocks, total) })).sort((a, b) => a.at - b.at);
type Placed = ReturnType<typeof sorted>[number];

/** What each kind of block can look back at, as the marks drawn on the blocks. */
export function KindsKey({ blocks, title }: { blocks: InsideBlocks; title: string }) {
  return (
    <div className="kinds-key">
      <b>{title}</b>
      {kindsIn(blocks).map(([kind], index) => {
        const reach = looksBack(kind, blocks);
        return <span key={kind}><i style={{ width: KEY_WIDTH * REACH[kind] }} />{reach === null ? "everything" : `${reach} pieces${index === 0 ? " of text" : ""}`}</span>;
      })}
    </div>
  );
}

/** Puts each curve's name where neither a curve nor another name passes, or nowhere. */
function namesOf(own: Placed[], group: InsideGroup, looks: InsideGroup["looks"], x: (at: number) => number, y: (share: number) => number, total: number) {
  const used: { left: number; base: number }[] = [];
  const share = (place: Placed, name: string) => rateOf(place.scores[name]!);
  const heightAt = (name: string, px: number) => {
    const next = Math.max(own.findIndex((place) => x(place.at) >= px), 0);
    const [after, before] = [own[next]!, own[Math.max(next - 1, 0)]!];
    const along = after === before ? 0 : (px - x(before.at)) / (x(after.at) - x(before.at));
    return y(share(before, name) + along * (share(after, name) - share(before, name)));
  };
  const apart = (place: Placed) => Math.abs(share(place, looks[0]!.name) - share(place, looks.at(-1)!.name));
  const tips = [own.at(-1)!, own[0]!].sort((a, b) => apart(b) - apart(a));
  return looks.map((look) => {
    const wide = wideOf(look.short);
    const spots = tips.flatMap((place) => TRIES.map((shift) => {
      const end = place.at === total;
      return { end, left: end ? x(total) - 4 - wide : x(0) + 6, base: y(share(place, look.name)) + shift };
    }));
    const spot = spots.find(({ base, left }) => base < y(0) - 2 && base > y(1) + 10
      && !used.some((other) => Math.abs(other.base - base) < 16 && Math.abs(other.left - left) < 90)
      && Array.from({ length: LOOKS + 1 }, (_, step) => step / LOOKS).every((along) => looks.every(({ name }) => {
        const line = heightAt(name, left + along * wide);
        return line < base - 14 || line > base + 6;
      })));
    if (spot) used.push(spot);
    return { look, spot };
  });
}

function Curves({ found, group, spot, others, x, y, width }: { found: Measured; group: InsideGroup; spot: Spot; others: boolean; x: (at: number) => number; y: (share: number) => number; width: number }) {
  const total = found.blocks.kinds.length;
  const own = sorted(found.lines[spot.side], spot.side, total);
  const at = placeOf(spot.side, spot.blocks, total);
  const now = own.find((place) => place.at === at)!;
  const looks = looksIn(group, now);
  const asked = now.scores[looks[0]!.name]![1];
  const path = (line: Placed[], name: string) => line.map((place, index) => `${index ? "L" : "M"}${x(place.at).toFixed(1)} ${y(rateOf(place.scores[name]!)).toFixed(1)}`).join("");
  const edge = (line: Placed[], name: string, side: 2 | 3) => line.map((place) => `${x(place.at).toFixed(1)} ${y((place.scores[name] as InsideScore)[side]).toFixed(1)}`);
  return (
    <>
      {[0, 0.5, 1].map((share) => (
        <g key={share}><line className="rule" x1={PAD.left} x2={width - PAD.right} y1={y(share)} y2={y(share)} /><text x={PAD.left - 10} y={y(share) + 4} textAnchor="end">{Math.round(share * asked)}</text></g>
      ))}
      {namesOf(own, group, looks, x, y, total).map(({ look, spot: free }) => (
        <g key={look.name} style={{ "--curve": colourOf(look) } as React.CSSProperties}>
          <path className="band" d={`M${[...edge(own, look.name, 3), ...edge(own, look.name, 2).reverse()].join("L")}Z`} />
          {others && found.twins.map((twin) => <path key={twin.version} data-other d={path(sorted(twin[spot.side], spot.side, total), look.name)} />)}
          <path d={path(own, look.name)} />
          {own.map((place) => <circle key={place.at} cx={x(place.at)} cy={y(rateOf(place.scores[look.name]!))} r={2.5} />)}
          <circle data-now cx={x(at)} cy={y(rateOf(now.scores[look.name]!))} r={7} />
          {free && <text className="curve-name" x={free.end ? x(total) - 4 : free.left} y={free.base} textAnchor={free.end ? "end" : "start"}>{look.short}</text>}
        </g>
      ))}
      <text className="tag" x={Math.min(Math.max(x(at), PAD.left + 52), width - 60)} y={PAD.top - 14} textAnchor="middle">{labelOf(spot, total)}</text>
    </>
  );
}

type Line = { found: Measured; group: InsideGroup; spot: Spot; others: boolean; onMove: (spot: Spot) => void };

/** The blocks of a model, and above them, once measured, the scores at each place of the line. */
export function Stack({ blocks, line }: { blocks: InsideBlocks; line?: Line }) {
  const box = useRef<HTMLDivElement>(null);
  const grip = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const [dragging, setDragging] = useState(false);
  const { kinds } = blocks;
  const total = kinds.length;
  const x = (at: number) => PAD.left + (at / total) * (width - PAD.left - PAD.right);
  const y = (share: number) => PAD.top + (1 - share) * PLOT;
  const strip = line ? PAD.top + PLOT + 22 : 4;
  const cell = x(1) - x(0);
  const gap = Math.min(4, cell * 0.12);
  const room = cell * 0.72 - gap;
  const at = line ? placeOf(line.spot.side, line.spot.blocks, total) : 0;
  const kept = (index: number) => Boolean(line) && (line!.spot.side === "first" ? index < at : index >= at);
  const places = line ? line.found.lines[line.spot.side].map((place) => placeOf(line.spot.side, place.blocks, total)).sort((a, b) => a - b) : [];
  const go = (to: number) => {
    const nearest = places.reduce((best, place) => (Math.abs(place - to) < Math.abs(best - to) ? place : best));
    if (nearest !== at) line!.onMove({ side: line!.spot.side, blocks: placeOf(line!.spot.side, nearest, total) });
  };
  const step = (by: number) => places[Math.max(0, Math.min(places.length - 1, places.indexOf(at) + by))]!;
  const pointed = (event: React.PointerEvent) => ((event.clientX - box.current!.getBoundingClientRect().left - PAD.left) / (width - PAD.left - PAD.right)) * total;
  const press = (event: React.KeyboardEvent) => {
    const to = { ArrowRight: () => step(1), ArrowUp: () => step(1), ArrowLeft: () => step(-1), ArrowDown: () => step(-1), PageUp: () => step(4), PageDown: () => step(-4), Home: () => 0, End: () => total }[event.key];
    if (!to) return;
    event.preventDefault();
    go(to());
  };
  const drag = line && {
    onPointerDown: (event: React.PointerEvent<HTMLDivElement>) => {
      if (event.button) return;
      setDragging(true);
      event.currentTarget.setPointerCapture(event.pointerId);
      grip.current?.focus({ preventScroll: true });
      go(pointed(event));
    },
    onPointerMove: (event: React.PointerEvent) => { if (dragging) go(pointed(event)); },
    onPointerUp: () => setDragging(false),
    onPointerCancel: () => setDragging(false),
  };
  const now = line?.found.lines[line.spot.side].find((place) => place.blocks === line.spot.blocks);
  const numbers = [...new Set([1, ...[1, 2, 3].map((quarter) => Math.round((quarter * total) / 4)), total])];
  return (
    <div ref={box} className="stack" {...drag}>
      <svg aria-hidden width={width} height={strip + BLOCK + 24}>
        {cell > LEAST_CELL && (
          <>
            {line && <Curves {...line} x={x} y={y} width={width} />}
            {kinds.map((kind, index) => (
              <g key={index}>
                <rect className="block" data-kept={kept(index)} x={x(index) + gap / 2} y={strip} width={cell - gap} height={BLOCK} rx={Math.min(6, cell / 5)} />
                <rect className="reach" data-kept={kept(index)} x={x(index + 1) - gap / 2 - cell * 0.14 - room * REACH[kind]} y={strip + BLOCK - 12} width={room * REACH[kind]} height={4} rx={2} />
              </g>
            ))}
            {numbers.map((block) => <text key={block} x={(x(block - 1) + x(block)) / 2} y={strip + BLOCK + 18} textAnchor="middle">{block}</text>)}
            {line && <line className="line" x1={x(at)} x2={x(at)} y1={PAD.top - 6} y2={strip + BLOCK + 4} />}
          </>
        )}
      </svg>
      {line && now && (
        <div
          ref={grip} className="grip" role="slider" tabIndex={0} aria-label="Blocks that keep their training" aria-valuemin={0} aria-valuemax={total} aria-valuenow={at}
          aria-valuetext={`${labelOf(line.spot, total)}: ${looksIn(line.group, now).map((look) => `${look.title}, ${countOf(now.scores[look.name]!)}`).join(". ")}`}
          style={{ left: x(at), top: strip + BLOCK / 2 }} onKeyDown={press}
        />
      )}
    </div>
  );
}

