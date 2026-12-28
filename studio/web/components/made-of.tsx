"use client";

import { useRef, useState } from "react";
import { Choice, Group, Note } from "@/components/kit";
import { blockOf, numbers, roughly, saidOf, shareTrained, trainedOf, type Trains, withAttention } from "@/lib/architecture";
import { count, memory, METHOD_NAMES } from "@/lib/format";
import { looksBack } from "@/lib/inside";
import type { RunForm } from "@/lib/run-form";
import type { Architecture, Model } from "@/lib/types";
import { useWidth } from "@/lib/use-width";

type Known = Model & { architecture: Architecture };
type Drawn = { model: Known; at: number; how: Trains };

const WIDEST = 2048;
const [ROW, ONE, GAP] = [52, 64, 2];
const NAMED_FROM = 78;
const MOST_ROOM = 420;
const FIRST_SHOWN = 3;
const REACH = { conv: 4, sliding_attention: 8, full_attention: 16 };
const SEVERAL_ROWS_OF_HEADS = 40;
const isKnown = (model: Model): model is Known => model.architecture !== null;
const lengthOf = ({ parameters, width }: Architecture) => parameters / width;
const placeIn = ({ architecture }: Known, at: number) => Math.min(at, architecture.kinds.length);
const summed = ({ look, feed }: ReturnType<typeof blockOf>) => look.numbers + feed.numbers;

function lookOf({ architecture }: Known, at: number): string {
  const kind = architecture.kinds[at - 1]!;
  const back = looksBack(kind, architecture);
  return kind === "conv" ? `Looks at the ${back} pieces before` : `Attention over ${back === null ? "everything" : `${back} pieces`}, ${architecture.heads} heads`;
}

/** Every area is a number of weights, on one scale for both models: a narrower model is lower, a bigger one longer. */
function LineUp({ model, at, how, room, most, onMove }: Drawn & { room: number; most: number; onMove: (at: number) => void }) {
  const { architecture: made } = model;
  const total = made.kinds.length;
  const now = placeIn(model, at);
  const high = (ROW * made.width) / WIDEST;
  const words = (made.parts.vocabulary.parameters / made.width) * most;
  let end = words;
  const cells = made.kinds.map((kind, index) => {
    const wide = (summed(blockOf(made, index, how)) / made.width) * most;
    const left = end + GAP;
    end = left + wide;
    return { left, wide, far: REACH[kind] };
  });
  const from = how.method === "full" ? 0 : words + GAP;
  const press = (event: React.KeyboardEvent) => {
    const to = { ArrowRight: now + 1, ArrowUp: now + 1, ArrowLeft: now - 1, ArrowDown: now - 1, Home: 1, End: total }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    onMove(Math.max(1, Math.min(total, to)));
  };
  return (
    <div className="line-up" tabIndex={0} role="slider" aria-label={`Block of ${model.name}`} aria-valuemin={1} aria-valuemax={total} aria-valuenow={now} aria-valuetext={`Block ${now} of ${total}. ${lookOf(model, now)}`} onKeyDown={press}>
      {room > 0 && (
        <svg width={room} height={high + 7} aria-hidden>
          <rect className="words" x={0.5} y={0.5} width={words - 1} height={high - 1} rx={3} />
          {words > NAMED_FROM && <text x={words / 2} y={high / 2 + 4} textAnchor="middle">Vocabulary</text>}
          {cells.map(({ left, wide, far }, index) => (
            <g key={index}>
              <rect className="cell" data-now={index + 1 === now} x={left} width={wide} height={high} rx={3} onClick={() => onMove(index + 1)} />
              <rect className="far" data-now={index + 1 === now} x={left + (wide - 4) / 2} y={high - 6 - far} width={4} height={far} rx={2} />
            </g>
          ))}
          <rect className="trained" x={from} y={high + 4} width={end - from} height={3} />
        </svg>
      )}
    </div>
  );
}

function OneBlock({ model, at, how, scale }: Drawn & { scale: number }) {
  const { architecture: made } = model;
  const place = placeIn(model, at);
  const block = blockOf(made, place - 1, how);
  const high = (ONE * made.width) / WIDEST;
  const narrow = 50 - 50 * (made.width / made.feed_forward);
  const conv = block.kind === "conv";
  const part = (name: "look" | "feed", inside: React.ReactNode) => {
    const length = (value: number) => (value / made.width) * scale;
    const gold = how.method === "full" ? 0 : Math.max(1.5, length(block[name].trained));
    return <i data-part={name} style={{ width: length(block[name].numbers), height: high, "--lora": `${gold}px` } as React.CSSProperties}>{inside}</i>;
  };
  return (
    <>
      <div className="one-block" aria-hidden>
        {part("look", <span className="heads" data-kind={conv ? "conv" : undefined} style={!conv && high < SEVERAL_ROWS_OF_HEADS ? { gridTemplateColumns: "repeat(8, 3px)", gap: 3 } : undefined}>{Array.from({ length: conv ? made.conv! : made.heads }, (_, index) => <u key={index} />)}</span>)}
        {part("feed", <svg className="fan" viewBox="0 0 100 100" preserveAspectRatio="none"><path d={`M0 ${narrow}L50 0L100 ${narrow}V${100 - narrow}L50 100L0 ${100 - narrow}Z`} /></svg>)}
      </div>
      <div className="made-parts"><span>{lookOf(model, place)}</span><span>Feed-forward, widens to {count(made.feed_forward)} and back</span></div>
    </>
  );
}

/** The marks of the drawing, for both models. The vocabulary is named here when its own box is too small for it. */
function Key({ models, how, vocabulary }: { models: Known[]; how: Trains; vocabulary: boolean }) {
  const backs = (kind: "conv" | "sliding_attention") => [...new Set(models.filter(({ architecture }) => architecture.kinds.includes(kind)).map(({ architecture }) => looksBack(kind, architecture)!))].sort((a, b) => a - b).join(" or ");
  const [few, some] = [backs("conv"), backs("sliding_attention")];
  return (
    <div className="kinds-key">
      <span>Each block looks back at</span>
      {few && <span><i style={{ height: REACH.conv }} />{few} pieces of text</span>}
      {some && <span><i style={{ height: REACH.sliding_attention }} />{some}</span>}
      <span><i style={{ height: REACH.full_attention }} />everything</span>
      {vocabulary && <span><i className="key-words" />vocabulary</span>}
      <span><i className="key-lora" style={{ width: 14, height: 3 }} />{how.method === "full" ? "trained, all of it" : `where ${METHOD_NAMES[how.method]} trains`}</span>
    </div>
  );
}

function Drawing({ form, model, how }: { form: RunForm; model: Known; how: Trains }) {
  const [beside, setBeside] = useState("");
  const [at, setAt] = useState(FIRST_SHOWN);
  const [row, cell] = [useRef<HTMLDivElement>(null), useRef<HTMLDivElement>(null)];
  const [room, space] = [useWidth(row), Math.min(MOST_ROOM, useWidth(cell))];
  const others = form.studio.models.filter(isKnown).filter((entry) => entry.id !== model.id);
  const other = others.find((entry) => entry.id === beside);
  const models = other ? [model, other] : [model];
  const [title, line] = saidOf(model, other);
  const totals = models.map(({ architecture }) => architecture.kinds.length);
  const most = (room - GAP * Math.max(...totals)) / Math.max(...models.map(({ architecture }) => lengthOf(architecture)));
  const widest = Math.max(...models.flatMap(({ architecture }) => architecture.kinds.map((_, index) => summed(blockOf(architecture, index, how)) / architecture.width)));
  const method = METHOD_NAMES[how.method];
  const whole = how.method === "full";
  const said = !other ? `Block ${placeIn(model, at)} of ${totals[0]}` : at > Math.min(...totals) ? `Blocks ${models.map((entry) => placeIn(entry, at)).join(" and ")}` : `Block ${at} of each`;
  const facts: [string, string, (made: Architecture, id: string) => string][] = [
    ["Attention heads", "Links it can follow at once", (made) => `${made.heads}, in ${withAttention(made) === made.kinds.length ? "every block" : `${withAttention(made)} blocks`}`],
    ["Key/value heads", "Fewer take less memory", (made) => String(made.key_value_heads)],
    ["Width", "Numbers per piece of text", (made) => count(made.width)],
    ["Reads at most", "Question and answer together", (made) => `${count(made.context)} pieces`],
    ["Vocabulary", "Pieces of text it knows", (made) => count(made.vocabulary)],
    ["Memory to train", `${method}, ${form.paid ? "at Modal" : "on this Mac"}`, (_, id) => { const guess = form.guessOf(id, how.method); return memory(guess.memory_gb, guess.memory_measured); }],
    ["Memory to run", `In 8 bits, with ${count(model.architecture.running_tokens)} pieces of text`, (made) => memory(made.running_gb, false)],
    [`${method} trains`, whole ? "Every number, vocabulary included" : `An add-on, at rank ${how.rank}`, (made) => (whole ? `${numbers(made.parameters)} numbers` : `${roughly(how)}${numbers(trainedOf(made, how))} numbers, for a model of ${numbers(made.parameters)}`)],
  ];
  return (
    <div className="made">
      <div className="made-top">
        <div><h3>{title}</h3><p>{line}</p></div>
        <Choice label="Compare with" value={other?.id ?? ""} onChange={setBeside} options={[{ value: "", label: "No other model" }, ...others.map((entry) => ({ value: entry.id, label: entry.name }))]} />
      </div>
      <div className="line-ups">
        {models.map((entry, index) => (
          <div key={index} className="line-of">
            <span><b>{entry.name}</b>{totals[index]} blocks, {entry.architecture.gb.toFixed(1)} GB</span>
            <div ref={index === 0 ? row : undefined}><LineUp model={entry} at={at} how={how} room={room} most={most} onMove={setAt} /></div>
          </div>
        ))}
      </div>
      <Key models={models} how={how} vocabulary={models.every(({ architecture }) => (architecture.parts.vocabulary.parameters / architecture.width) * most <= NAMED_FROM)} />
      <table className="made-of" style={{ "--models": models.length } as React.CSSProperties}>
        <colgroup><col />{models.map((entry) => <col key={entry.id} />)}</colgroup>
        {other && <thead><tr><td />{models.map((entry) => <th key={entry.id} scope="col">{entry.name}</th>)}</tr></thead>}
        <tbody>
          <tr><th scope="row">One block<small>{said}. Choose another above</small></th>{models.map((entry, index) => <td key={index}><div ref={index === 0 ? cell : undefined}>{space > 0 && <OneBlock model={entry} at={at} how={how} scale={(space - GAP) / widest} />}</div></td>)}</tr>
          {facts.map(([name, why, value]) => {
            const values = models.map((entry) => value(entry.architecture, entry.id));
            return <tr key={name}><th scope="row">{name}<small>{why}</small></th>{values.map((own, index) => <td key={index} data-same={values.length > 1 && values[0] === values[1]}>{own}</td>)}</tr>;
          })}
        </tbody>
      </table>
    </div>
  );
}

/** How the chosen model is built, closed, and next to another one when the person asks. */
export function MadeOf({ form }: { form: RunForm }) {
  const { chosen, settings, versions } = form;
  if (!isKnown(chosen)) return null;
  const how: Trains = { method: versions[0]?.method ?? settings.method, rank: settings.lora_rank };
  const { kinds, gb } = chosen.architecture;
  return (
      <Group title="Inside the model" changed={false} value={`${kinds.length} blocks, ${gb.toFixed(1)} GB. ${METHOD_NAMES[how.method]} trains ${shareTrained(chosen.architecture, how)}`}>
        <Drawing form={form} model={chosen} how={how} />
        <Note>{chosen.licence}. {chosen.licence_note}.</Note>
      </Group>
  );
}
