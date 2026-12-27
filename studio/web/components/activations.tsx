"use client";

import Link from "next/link";
import { memo, useEffect, useRef, useState } from "react";
import { Button, Emojis, Fold, Switch } from "@/components/kit";
import { columnOf, type Drawn, isPicture, limitsOf, type Model, reachOf, runsOf, type Unit, unitAt, type ViewName, VIEWS } from "@/lib/activations";
import { count, percent, plural } from "@/lib/format";
import { KIND_NAMES, kindsIn, REACH } from "@/lib/inside";
import type { InsideBlocks } from "@/lib/types";
import { type Turn, useStill, useTurns } from "@/lib/use-turns";
import { useWidth } from "@/lib/use-width";

const [TOP, BOTTOM, NUMBERS] = [102, 78, 50];
const [WIDEST, NARROWEST, LEANS] = [34, 12.5, 16];
const [LANE, STACK, SIDE, BOX] = [148, 116, 136, 46];
const KIND_WIDTH = 18;
const LETTER = 6.4;
const EMPTY_COLUMNS = 32;
const LOOP_TOP = 1.5;
const LESS = 1.5;
const [EMOJI, EMOJI_WIDTH] = [20, 1.3];
const [HERE_WIDTH, FIGURE_LETTER, APART] = [124, 6, 10];

const rowOf = (blocks: number) => (blocks <= 16 ? 19 : blocks <= 24 ? 15 : 13);
const yOf = (block: number, row: number) => TOP + block * row;
type Spot = { block: number; column: number };

function Square({ x, y, wide, tall, share, late }: { x: number; y: number; wide: number; tall: number; share: number; late?: boolean }) {
  const part = Math.min(share, 1);
  const side = Math.sqrt(part);
  const [width, height] = [Math.max(2, side * (wide - 1.5)), Math.max(2, side * (tall - 1.5))];
  return <rect data-late={late || undefined} x={(x + (wide - width) / 2).toFixed(1)} y={(y + (tall - height) / 2).toFixed(1)} width={width.toFixed(1)} height={height.toFixed(1)} rx={(Math.min(width, height) / 3.2).toFixed(1)} style={{ "--v": `${Math.round(part * 100)}%` } as React.CSSProperties} />;
}

/** One piece of text through every block. Blocks after `front` have not run yet. */
const Column = memo(function Column({ values, column, top, x, wide, row, front }: { values: number[][]; column: number; top: number; x: number; wide: number; row: number; front: number }) {
  return <g className="col">{values.map((line, block) => <Square key={block} x={x} y={yOf(block, row)} wide={wide} tall={row} share={line[column]! / top} late={block >= front} />)}</g>;
});

function Rail({ blocks, row }: { blocks: InsideBlocks; row: number }) {
  const total = blocks.kinds.length;
  const numbers = [...new Set([1, ...[1, 2, 3].map((quarter) => Math.round((quarter * total) / 4)), total])];
  return (
    <>
      {numbers.map((block) => <text key={block} x={18} y={yOf(block - 1, row) + row / 2 + 4} textAnchor="end">{block}</text>)}
      {blocks.kinds.map((kind, block) => <rect key={block} className="kind" x={25} y={yOf(block, row) + row / 2 - 1.5} width={KIND_WIDTH * REACH[kind]} height={3} rx={1.5} />)}
    </>
  );
}

const Words = ({ text }: { text: string }) => runsOf(text).map((run, index) => <span key={index} className={run.picture ? "emoji" : undefined}><Emojis text={run.text} /></span>);
const shown = (unit: Unit) => (unit.whole ? unit.text.trim() || "·" : "…");
const Piece = ({ unit }: { unit: Unit }) => <span className={isPicture(unit.text) ? "emoji" : "as-text"}><Emojis text={shown(unit)} /></span>;
/** A character that needs several pieces fills up as they come. */
function Filling({ unit, place }: { unit: Unit; place: number }) {
  if (!unit.whole || place >= unit.to) return <Piece unit={unit} />;
  return <span className="half" style={{ "--part": (place - unit.from) / (unit.to - unit.from) } as React.CSSProperties}><span><Piece unit={unit} /></span><span aria-hidden><Piece unit={unit} /></span></span>;
}

function Plane({ message, blocks, view, turn, spot, onPick, onHover }: { message: Drawn; blocks: InsideBlocks; view: ViewName; turn: Turn; spot: Spot; onPick: (spot: Spot) => void; onHover: (spot: Spot | null) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const { start, last, tokens } = message;
  const total = blocks.kinds.length;
  const row = rowOf(total);
  const height = total * row;
  const now = Math.min(start + turn.step - 1, last);
  const pitch = Math.max(NARROWEST, Math.min(WIDEST, (width - NUMBERS - 24) / (last + 2)));
  const x = (column: number) => NUMBERS + column * pitch;
  const wide = Math.max(width, x(last + 2) + 24);
  const beside = x(last + 1) + 22;
  const roomy = beside + 80 < wide;
  const middle = x(start) + pitch / 2;
  const tight = roomy && middle + HERE_WIDTH / 2 > beside;
  const { top } = VIEWS[view];
  const writes = turn.step <= message.loop.trained.tokens.length;
  const ratio = columnOf(message.difference, now) / columnOf(message.control, now);
  const less = ratio >= LESS ? `${Math.round(ratio)} times less` : "About the same";
  const pushed = tight || middle + HERE_WIDTH / 2 > wide;
  const hereEnds = tight ? middle + 6 : Math.min(middle + HERE_WIDTH / 2, wide);
  const lessStarts = roomy ? beside : beside + pitch - less.length * FIGURE_LETTER;
  const meet = hereEnds + APART > lessStarts && lessStarts + less.length * FIGURE_LETTER + APART > hereEnds - HERE_WIDTH;
  const leans = pitch >= LEANS;
  const slanted = (at: number) => `translate(${at + pitch / 2 + (leans ? 0 : 4)} ${TOP - 9}) rotate(${leans ? -45 : -90})`;
  const ends = tokens.findIndex((token) => token.part !== "message") - 1;
  const under = (from: number, to: number, text: string) => (
    <><path className="span" d={`M${x(from) + 2} ${TOP + height + 9}H${x(to) + pitch - 2}`} />{(to - from + 1) * pitch > text.length * LETTER && <text x={(x(from) + x(to) + pitch) / 2} y={TOP + height + 26} textAnchor="middle">{text}</text>}</>
  );
  useEffect(() => {
    const own = box.current!;
    if (own.scrollWidth > own.clientWidth) own.scrollLeft = NUMBERS + now * pitch - own.clientWidth / 2;
  }, [now, pitch]);
  const reached = turn.whole ? last : now;
  const at = (event: React.MouseEvent): Spot | null => {
    const area = event.currentTarget.getBoundingClientRect();
    const [column, block] = [Math.floor(((event.clientX - area.left) / area.width) * (last + 1)), Math.floor(((event.clientY - area.top) / area.height) * total)];
    return column < 0 || column > reached || block < 0 || block >= total ? null : { block, column };
  };
  const press = (event: React.KeyboardEvent) => {
    const by = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1], Home: [0, -Infinity], End: [0, Infinity], PageUp: [-Infinity, 0], PageDown: [Infinity, 0] }[event.key];
    if (!by || turn.playing) return;
    event.preventDefault();
    onPick({ block: Math.max(0, Math.min(total - 1, spot.block + by[0]!)), column: Math.max(0, Math.min(reached, spot.column + by[1]!)) });
  };
  return (
    <div className="plane" ref={box}>
      <div className="sheet" style={{ width: width ? wide : undefined, height: TOP + height + BOTTOM }}>
        {width > 0 && (
          <svg aria-hidden width={wide} height={TOP + height + BOTTOM}>
            <Rail blocks={blocks} row={row} />
            {tokens.slice(0, start + 1).map((token, column) => token.part === "message"
              ? <text key={column} className="piece" transform={slanted(x(column))}>{token.text.trim() || "·"}</text>
              : <circle key={column} className="mark-dot" cx={x(column) + pitch / 2} cy={TOP - 12} r={1.5} />)}
            {message.units.trained.map((unit) => {
              const [from, to] = [start + 1 + unit.from, start + unit.to];
              return (
                <g key={unit.from} data-late={!turn.whole && to > now}>
                  {isPicture(unit.text)
                    ? <><text className="unit" style={{ fontSize: Math.min(EMOJI, ((to - from + 1) * pitch - 2) / EMOJI_WIDTH) }} x={(x(from) + x(to) + pitch) / 2} y={TOP - 18} textAnchor="middle">{unit.text.trim()}</text><path className="span" d={`M${x(from) + 2} ${TOP - 8}H${x(to) + pitch - 2}`} /></>
                    : <text className="piece" transform={slanted(x(from))}>{shown(unit)}</text>}
                </g>
              );
            })}
            {tokens.slice(0, last + 1).map((_, column) => <Column key={column} values={message[view]} column={column} top={top} x={x(column)} wide={pitch} row={row} front={turn.whole || column < now || (column === now && !writes) ? total : column === now ? turn.front : 0} />)}
            {under(0, ends, "The message")}
            {last > start && under(start + 1, last, "The answer")}
            <path className="pointer" d={`M${middle} ${TOP + height + 6}v26`} />
            <text className="here" x={pushed ? hereEnds : middle} y={TOP + height + 46} textAnchor={pushed ? "end" : "middle"}>The answer starts here</text>
            {view === "difference" && (
              <>
                <Column values={message.control} column={now} top={top} x={beside} wide={pitch} row={row} front={total} />
                <text className="piece" transform={`translate(${beside + pitch / 2 + 4} ${TOP - 9}) rotate(-90)`}>Random change</text>
                <path className="span" d={`M${beside + 2} ${TOP + height + 9}h${pitch - 4}`} />
                <text x={roomy ? beside : beside + pitch} y={TOP + height + (meet ? 66 : 46)} textAnchor={roomy ? "start" : "end"}>{less}</text>
              </>
            )}
            <rect className="now" x={x(now) - 1} y={TOP - 2} width={pitch + 2} height={height + 4} rx={5} />
            <rect className="chosen" x={x(spot.column) - 0.5} y={yOf(spot.block, row) - 0.5} width={pitch + 1} height={row + 1} rx={4} />
          </svg>
        )}
        <div
          className="cells" tabIndex={0} role="application" aria-roledescription="grid of blocks and pieces" aria-label="Activations. Use the arrow keys to move." aria-describedby="cell"
          style={{ left: NUMBERS, top: TOP, width: (last + 1) * pitch, height }} onKeyDown={press}
          onPointerMove={(event) => { if (!turn.playing && event.pointerType === "mouse") onHover(at(event)); }}
          onPointerLeave={() => onHover(null)}
          onClick={(event) => { const found = at(event); if (found && !turn.playing) onPick(found); }}
        />
      </div>
    </div>
  );
}

/** One model writing its own answer. The path is the loop: out of the last block, back up, onto the end of the text. */
function Lane({ name, title, message, blocks, turn }: { name: Model; title: string; message: Drawn; blocks: InsideBlocks; turn: Turn }) {
  const path = useRef<SVGPathElement>(null);
  const [row, total] = [rowOf(blocks.kinds.length), blocks.kinds.length];
  const bottom = TOP + total * row;
  const { tokens, added, finished } = message.loop[name];
  const units = message.units[name];
  const passes = tokens.length;
  const { step, front, travel, landed } = turn;
  const over = step > passes;
  const written = Math.min(step, passes) - 1 - (travel !== null && !over ? 1 : 0) + (over && !finished ? 1 : 0);
  const open = written > 0 ? unitAt(units, written) : undefined;
  const done = units.filter((unit) => unit.to <= written).map((unit) => (unit.whole ? unit.text : "…")).join("");
  const next = unitAt(units, step);
  const line = path.current;
  const dot = travel !== null && !over && line ? line.getPointAtLength(line.getTotalLength() * travel) : null;
  return (
    <div className="lane" data-lane={name} style={{ height: bottom + BOTTOM }}>
      <h3>{title}</h3>
      <p className="so-far-box"><span><Words text={done} />{open && written < open.to && <Filling unit={open} place={written} />}<i /></span></p>
      <svg width={LANE} height={bottom + BOTTOM} aria-hidden>
        <path ref={path} className="loop-line" d={`M${STACK - 14} ${bottom + 38}H${SIDE - 10}Q${SIDE} ${bottom + 38} ${SIDE} ${bottom + 28}V${BOX + 10}Q${SIDE} ${BOX} ${SIDE - 10} ${BOX}H${STACK + 5}`} />
        <path className="loop-head" d={`M${STACK + 9} ${BOX - 4}l-5 4 5 4`} />
        <path className="loop-line" d={`M${STACK / 2} ${TOP - 24}V${TOP - 4}M${STACK / 2} ${bottom + 2}v12`} />
        {blocks.kinds.map((_, block) => (
          <g key={block}>
            <rect className="slot" x={0} y={yOf(block, row) + 1} width={STACK} height={row - 2} rx={4} />
            {!over && block < front && <rect className="bar-of" x={0} y={yOf(block, row) + 1} width={Math.max(4, Math.min(added[block]![step - 1]! / LOOP_TOP, 1) * STACK)} height={row - 2} rx={4} />}
          </g>
        ))}
        {dot && <circle className="traveller" cx={dot.x} cy={dot.y} r={6} />}
      </svg>
      <div className="out" style={{ top: bottom + 16 }}>
        {over ? <span>{finished ? "Finished" : `Cut at ${passes} pieces`}</span>
          : landed && (next ? <><b><Filling unit={next} place={step} /></b><span>{next.to - next.from === 1 ? "1 piece" : `piece ${step - next.from} of ${next.to - next.from}`}</span></>
            : <><b><span className="as-text">Stop</span></b><span>{plural(passes - 1, "piece")}</span></>)}
      </div>
    </div>
  );
}

function Scale({ view }: { view: ViewName }) {
  const { marks, top } = VIEWS[view];
  return (
    <div>
      <dt>Scale, always the same</dt>
      <dd className="scale">{marks.map((mark, index) => <span key={mark}><svg className="col" width={22} height={16} aria-hidden><Square x={0} y={0} wide={22} tall={16} share={mark / top} /></svg>{percent(mark)}{index === marks.length - 1 && " or more"}</span>)}</dd>
      <dd className="bars">Bars: how far each block moves it</dd>
    </div>
  );
}

function Reads({ message, blocks, spot: { block, column }, view, quiet }: { message: Drawn; blocks: InsideBlocks; spot: Spot; view: ViewName; quiet: boolean }) {
  const { start, tokens, units } = message;
  const token = tokens[column]!;
  const own = token.part === "answer" ? unitAt(units.trained, column - start) : undefined;
  const next = column >= start ? unitAt(units.trained, column - start + 1) : undefined;
  const cut = !message.loop.trained.finished && column === message.last;
  const piece = column === start ? "The last mark" : own ? <><Piece unit={own} />{own.to - own.from > 1 && ` piece ${column - start - own.from} of ${own.to - own.from}`}</> : token.special || !token.text.trim() ? "A mark" : token.text.trim();
  const says = column < start ? (token.part === "message" ? "In the message" : "Before the answer") : next ? <>Chooses the next piece, <Piece unit={next} /></> : cut ? "The measure stops here" : "Chooses to stop";
  const at = (name: ViewName) => percent(message[name][block]![column]!);
  const kind = blocks.kinds[block]!;
  return (
    <div className="reads">
      <dl id="cell" aria-live={quiet ? "off" : "polite"}>
        <div><dt>Block</dt><dd><b>{block + 1}</b><span>{KIND_NAMES[kind]}</span></dd></div>
        <div><dt>Piece</dt><dd><b>{piece}</b><span>{says}</span></dd></div>
        <div><dt>Difference</dt><dd><b>{at("difference")}</b><span>Random change, {at("control")}</span></dd></div>
        <div><dt>Before and after</dt><dd><b>{at("before")}<small> to </small>{at("after")}</b><span>How far this block moves it</span></dd></div>
        <Scale view={view} />
      </dl>
    </div>
  );
}

function Moved({ message, width, spot: { block, column } }: { message: Drawn; width: number; spot: Spot }) {
  const numbers = message.moved[block]![column]!;
  return (
    <Fold title="The numbers that changed most">
      <p className="quiet">Block {block + 1}, {count(width)} numbers for this piece. These {numbers.length} changed the most.</p>
      <table className="table moved"><thead><tr><th scope="col">Place</th><th scope="col" className="end">Before</th><th scope="col" className="end">After</th></tr></thead>
        <tbody>{numbers.map(([place, before, after]) => <tr key={place}><td className="num">{count(place + 1)}</td><td className="num end">{before.toFixed(3)}</td><td className="num end">{after.toFixed(3)}</td></tr>)}</tbody></table>
    </Fold>
  );
}

function BlocksKey({ blocks }: { blocks: InsideBlocks }) {
  return <div className="kinds-key"><b>Each block looks back at</b>{kindsIn(blocks).map(([kind]) => <span key={kind}><i style={{ width: KIND_WIDTH * REACH[kind] }} />{reachOf(kind, blocks)}</span>)}</div>;
}

/** The blocks of a model with nothing measured yet. */
export function EmptyStack({ blocks }: { blocks: InsideBlocks }) {
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const row = rowOf(blocks.kinds.length);
  const wide = Math.min(WIDEST, (width - NUMBERS) / EMPTY_COLUMNS);
  const columns = width ? Math.floor((width - NUMBERS) / wide) : 0;
  return (
    <section className="activations" data-bare aria-label="The blocks of the model">
      <div className="plane" ref={box}><svg aria-hidden width={width} height={TOP + blocks.kinds.length * row + 12}><Rail blocks={blocks} row={row} /><g className="col empty">{blocks.kinds.map((_, block) => Array.from({ length: columns }, (_, column) => <Square key={`${block}-${column}`} x={NUMBERS + column * wide} y={yOf(block, row)} wide={wide} tall={row} share={0} />))}</g></svg></div>
      <div className="ends"><BlocksKey blocks={blocks} /></div>
    </section>
  );
}

/** One message through both models: the grid, the loop beside it, and what a square holds. */
export function Seen({ message, blocks, width, version, picker, below }: { message: Drawn; blocks: InsideBlocks; width: number; version: number; picker: React.ReactNode; below: React.ReactNode }) {
  const still = useStill();
  const total = blocks.kinds.length;
  const { turn, play, pause, back, next } = useTurns(message.steps, total, still);
  const [view, setView] = useState<ViewName>("difference");
  const now = Math.min(message.start + turn.step - 1, message.last);
  const [picked, setPicked] = useState<Spot & { step: number }>({ block: total - 1, column: now, step: turn.step });
  const [hover, setHover] = useState<Spot | null>(null);
  const spot = { block: picked.block, column: picked.step === turn.step ? picked.column : now };
  const look = (turn.playing ? null : hover) ?? spot;
  const move = (act: () => void) => () => { setHover(null); act(); };
  const pick = (to: Spot) => {
    setHover(null);
    setPicked({ ...to, step: turn.step });
  };
  return (
    <section className="activations" aria-label="Activations and the loop">
      <div className="act-bar">
        {picker}
        <Switch label="What to show" value={view} onChange={(value) => setView(value as ViewName)} options={Object.entries(VIEWS).map(([value, { name }]) => ({ value, label: name }))} />
        <div className="play">
          <span className="quiet num">Piece {turn.step} of {message.steps}</span>
          <Button disabled={turn.step === 1} onClick={move(back)}>Back</Button>
          <Button disabled={turn.step === message.steps} onClick={move(next)}>Next piece</Button>
          {!still && <Button kind="main" onClick={move(turn.playing ? pause : play)}>{turn.playing ? "Pause" : turn.step === message.steps ? "Play again" : "Play"}</Button>}
        </div>
      </div>
      {below}
      <div className="field-of">
        <div className="plane-box"><p className="quiet">{VIEWS[view].says(version)}</p><Plane message={message} blocks={blocks} view={view} turn={turn} spot={look} onPick={pick} onHover={setHover} /></div>
        <Lane name="original" title="Original" message={message} blocks={blocks} turn={turn} />
        <Lane name="trained" title={`Version ${version}`} message={message} blocks={blocks} turn={turn} />
      </div>
      <Reads message={message} blocks={blocks} spot={look} view={view} quiet={turn.playing || hover !== null} />
      <div className="ends"><p className="quiet">A big difference isn&apos;t proof that a block matters. <Link className="link" href={`/models/inside/?version=${version}`}>Move the line in Blocks</Link> to test that.</p><BlocksKey blocks={blocks} /></div>
      <Moved message={message} width={width} spot={look} />
      <Fold title="What this shows, and what it doesn't"><div className="limits">{limitsOf(message, version).map((line) => <p key={line}>{line}</p>)}</div></Fold>
    </section>
  );
}
