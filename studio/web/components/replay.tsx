"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Glyph } from "@/components/glyph";
import { Button, Fold, Paragraph } from "@/components/kit";
import { type Frame, guessedBy, endOf, type Kind, layers, letterOf, listed, missingIn, replay, type SavedGame, type SideName } from "@/lib/replay";
import { useWidth } from "@/lib/use-width";

const TURN_MS = 1_100;
const [DOT, GOAL, LEVEL, UNDER, TOP] = [17, 23, 70, 20, 5];
const [WIDEST_STEP, BEND, ROOM_FOR_NUMBERS, NUMBER_SIDE, HALO] = [96, 0.45, 58, 8, 4];
const SHAPES: Record<Exclude<Kind, "start">, React.ReactNode> = {
  asks: <circle cx="5" cy="5" r="3.5" />, makes: <circle cx="5" cy="5" r="3.5" />, refused: <path d="m2 2 6 6M8 2 2 8" />, won: <path d="m1.5 5.5 2.5 2.5 4.5-6" />,
};
const SAID: Record<Kind, string> = { start: "start", asks: "asks", makes: "makes", refused: "refused", won: "won" };
const LEGEND = ["Round: to make", "Square: held at the start", "Filled: made", "Dashed: recipe not asked", "Red ring: refused at this turn", "Small number: held now"];

const letterIn = (game: SavedGame, code: string) => {
  const place = game.items.findIndex((item) => item.code === code);
  return place < 0 ? `“${code}”` : letterOf(place);
};
const amountIn = (game: SavedGame, amount: number, code: string) => `${amount}\u00a0${letterIn(game, code)}`;

function Outline({ look, x, y, square, goal, more }: { look: string; x: number; y: number; square: boolean; goal: boolean; more: number }) {
  if (square) return <rect className={look} x={x - DOT + 2 - more} y={y - DOT + 2 - more} width={2 * (DOT - 2 + more)} height={2 * (DOT - 2 + more)} rx={6 + more} />;
  if (goal) return <rect className={look} x={x - GOAL - more} y={y - DOT - more} width={2 * (GOAL + more)} height={2 * (DOT + more)} rx={DOT + more} />;
  return <circle className={look} cx={x} cy={y} r={DOT + more} />;
}

/** The true recipe, also where the model never looked: that is how a reader sees what it missed. */
function Tree({ game, frame }: { game: SavedGame; frame: Frame }) {
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const { lines, ways } = useMemo(() => layers(game), [game]);
  const height = lines.length * LEVEL - UNDER;
  const room = (bend: boolean) => (bend ? BEND : 1);
  const wide = lines.map((line) => line.reduce((sum, dot) => sum + room(!dot.item), 0));
  const step = Math.min(WIDEST_STEP, (width - 12) / Math.max(...wide));
  const at = new Map<string, [number, number]>();
  lines.forEach((line, depth) => {
    let x = width / 2 - NUMBER_SIDE - (wide[depth]! * step) / 2;
    for (const dot of line) {
      const own = room(!dot.item) * step;
      at.set(dot.code, [x + own / 2, DOT + TOP + depth * LEVEL]);
      x += own;
    }
  });
  const drawn = (way: string[]) => way.slice(1).map((code, index) => {
    const [[x1, y1], [x2, y2]] = [at.get(way[index]!)!, at.get(code)!];
    const [from, to] = [index === 0 ? y1 + DOT : y1, index === way.length - 2 ? y2 - DOT : y2];
    const middle = (from + to) / 2;
    return `${index === 0 ? `M${x1} ${from}` : ""}C${x1} ${middle} ${x2} ${middle} ${x2} ${to}`;
  }).join("");
  const made = game.items.filter((item) => frame.made.get(item.code)).map((item) => letterIn(game, item.code)).join(", ");
  return (
    <div ref={box} style={{ minHeight: height }}>
      {width > 0 && (
        <svg className="tree" role="img" viewBox={`0 0 ${width} ${height}`} height={height} aria-label={`Recipe of the goal. Made: ${made || "nothing"}.`}>
          {ways.map((way) => <path key={way.join()} data-known={frame.asked.has(way[0]!)} d={drawn(way)} />)}
          {lines.flat().map(({ code, item }) => {
            if (!item) return null;
            const [x, y] = at.get(code)!;
            const [goal, square] = [item === game.items[0], !item.recipe];
            const held = frame.held.get(code) ?? 0;
            const touched = frame.touched.includes(code);
            const shape = { x, y, square, goal };
            return (
              <g
                key={code} data-goal={goal} data-stock={square} data-known={square || frame.asked.has(code)} data-made={!square && (frame.made.get(code) ?? 0) >= (goal ? game.goal : item.use)}
                data-touched={touched} data-refused={touched && frame.kind === "refused"} data-none={(!square && !held) || step < ROOM_FOR_NUMBERS} data-tip={code} data-tip-always
              >
                <Outline look="halo" {...shape} more={HALO} /><Outline look="shape" {...shape} more={0} />
                <text x={x} y={y}>{letterIn(game, code)}</text><text className="held" x={x + (goal ? GOAL : DOT) + 6} y={y}>{held}</text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

function guessOf(game: SavedGame, frames: Frame[], now: number): string {
  const guessed = guessedBy(frames, now);
  if (guessed.length === 0) return "Nothing";
  const real = guessed.flatMap((code) => {
    const recipe = game.items.find((item) => item.code === code)?.recipe;
    return recipe ? [`${recipe.parts.map(([part, amount]) => amountIn(game, amount, part)).join(" + ")} make ${amountIn(game, recipe.gives, code)}`] : [];
  });
  return `${listed(guessed.map((code) => letterIn(game, code)))}, without asking.${real.length > 0 ? ` The real ${real.length > 1 ? "recipes" : "recipe"}: ${real.join(", ")}.` : ""}`;
}

function Side({ game, side, name, frames, turn, shown, quiet, onTurn }: { game: SavedGame; side: SideName; name: string; frames: Frame[]; turn: number; shown: boolean; quiet: boolean; onTurn: (turn: number) => void }) {
  const played = game[side]!;
  const now = Math.min(turn, frames.length - 1);
  const frame = frames[now]!;
  const refused = frames.filter((entry) => entry.kind === "refused").length;
  const turns = played.turns.length;
  const holds = game.items.filter((item) => (frame.held.get(item.code) ?? 0) > 0).map((item) => amountIn(game, frame.held.get(item.code)!, item.code)).join(", ");
  const missing = missingIn(game, frame).map(([code, amount]) => amountIn(game, amount, code)).join(", ");
  const facts = [["Holds", holds || "Nothing"], ["Missing", missing || "Nothing"], ["Guessed", guessOf(game, frames, now)]];
  return (
    <article className="side-view" data-shown={shown} aria-label={name}>
      <header><h3>{name}</h3><span data-won={played.won}>{endOf(played)}{played.won && ` in ${turns} turns`}, {refused ? `${refused} of ${turns}` : "none"} refused</span></header>
      <div className="strip" role="group" aria-label="Turns" style={{ "--turns": turns } as React.CSSProperties}>
        {frames.slice(1).map(({ kind }, index) => (
          <button key={index} type="button" tabIndex={-1} data-kind={kind} data-later={index + 1 > now} aria-current={index + 1 === now ? "step" : undefined} aria-label={`Turn ${index + 1}, ${SAID[kind]}`} onClick={() => onTurn(index + 1)}>
            <svg viewBox="0 0 10 10" aria-hidden>{kind !== "start" && SHAPES[kind]}</svg>
          </button>
        ))}
      </div>
      <Tree game={game} frame={frame} />
      <div className="said-turn" data-kind={frame.kind} aria-live={quiet ? "off" : "polite"}>
        {frame.kind === "start" ? <><p>Holds its starting items. It must make {game.goal} Goal.</p><p>No recipe asked yet.</p></> : <><p>{turn > now && `Turn ${now}, its last. `}{frame.call}</p><p>{frame.reply}</p></>}
      </div>
      <dl className="stock">{facts.map(([label, value]) => [<dt key={label}>{label}</dt>, <dd key={`${label} value`}>{value}</dd>])}</dl>
    </article>
  );
}

/** One game, every side at the same turn. It opens on the last one, so that the result is there before any click. */
export function Replay({ title, game, names, picks, children }: { title: string; game: SavedGame; names: Partial<Record<SideName, string>>; picks: React.ReactNode; children?: React.ReactNode }) {
  const sides = useMemo(() => (["original", "trained"] as const).flatMap((side) => (game[side] && names[side] ? [{ side, name: names[side], frames: replay(game, game[side]) }] : [])), [game, names]);
  const last = Math.max(...sides.map(({ frames }) => frames.length - 1));
  const [turn, setTurn] = useState(last);
  const [playing, setPlaying] = useState(false);
  const [which, setWhich] = useState<SideName>("trained");
  const running = playing && turn < last;
  const go = (to: number) => { setPlaying(false); setTurn(Math.max(0, Math.min(last, to))); };
  useEffect(() => {
    if (!running) return;
    const timer = window.setTimeout(() => setTurn((known) => Math.min(last, known + 1)), TURN_MS);
    return () => window.clearTimeout(timer);
  }, [running, turn, last]);
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (!by || event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey || (event.target as HTMLElement).closest("input, select, textarea, [role=menu]")) return;
      event.preventDefault();
      setPlaying(false);
      setTurn((known) => Math.max(0, Math.min(last, known + by)));
    };
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  }, [last]);
  const play = () => {
    if (running) return setPlaying(false);
    if (turn === last) setTurn(0);
    setPlaying(true);
  };
  return (
    <section className="section">
      <div className="play-bar">
        <h2>{title}</h2>{picks}
        <div className="moves">
          <output aria-live="off">Turn {turn} of {last}</output>
          <Button data-back aria-label="Previous turn" disabled={turn === 0} onClick={() => go(turn - 1)}><Glyph name="right" size={16} /></Button>
          <Button aria-label="Next turn" disabled={turn === last} onClick={() => go(turn + 1)}><Glyph name="right" size={16} /></Button>
          <Button kind="main" onClick={play}>{running ? "Pause" : turn === last ? "Replay" : "Play"}</Button>
        </div>
      </div>
      {sides.length > 1 && <div className="switch which" role="group" aria-label="Model">{sides.map(({ side, name }) => <button key={side} type="button" aria-pressed={side === which} onClick={() => setWhich(side)}>{name}</button>)}</div>}
      <div className="sides" data-alone={sides.length === 1 || undefined}>
        {sides.map(({ side, name, frames }) => <Side key={side} game={game} side={side} name={name} frames={frames} turn={turn} shown={sides.length === 1 || side === which} quiet={running} onTurn={go} />)}
      </div>
      <p className="note legend">{LEGEND.map((entry) => <span key={entry}>{entry}</span>)}</p>
      {children}
      <Fold title="What the letters stand for">
        <Paragraph>The game names its items with codes that mean nothing. Letters follow the recipe, from the goal down.</Paragraph>
        <dl className="codes">{game.items.map((item, index) => <div key={item.code}><dt>{letterOf(index)}</dt><dd>{item.code}</dd></div>)}</dl>
      </Fold>
    </section>
  );
}
