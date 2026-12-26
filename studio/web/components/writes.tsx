"use client";

import { ArrowRight } from "lucide-react";
import { useState } from "react";
import { Button, Emojis, Picker } from "@/components/kit";
import { count, plural } from "@/lib/format";
import { KIND_NAMES, kindsIn, looksBack, REACH, SHOWN_TOKENS, writtenIn } from "@/lib/inside";
import type { InsideBlocks, InsideShown } from "@/lib/types";
import { useCase } from "@/lib/use-case";

type Told = InsideShown & { pieces: string[] };
const [USUAL_PIECES, USUAL_PLACE] = [8, 4];

/** One real answer of the version, one token at a time. */
function Loop({ message, blocks, at, onMove }: { message: Told; blocks: InsideBlocks; at: number; onMove: (at: number) => void }) {
  const { short } = useCase();
  const whole = writtenIn(message.pieces);
  const total = message.pieces.length;
  const now = whole.find((group) => at > group.from && at <= group.to)!;
  const done = whole.filter((group) => group.to < at).map((group) => group.text).join("");
  const [size, nth] = [now.to - now.from, at - now.from];
  const look = short ? "emoji" : undefined;
  return (
    <div className="loop" data-words={!short} aria-live="polite">
      <div className="so-far"><span className="quiet small">Message, and answer so far</span><p className="bubble"><Emojis text={message.question} /></p><p className={look}><Emojis text={done} /><i /></p></div>
      <ArrowRight size={18} aria-hidden />
      <div className="mini"><span className="quiet small">{blocks.kinds.length} blocks</span><div>{blocks.kinds.map((kind, index) => <i key={index}><u style={{ height: `${REACH[kind] * 100}%` }} /></i>)}</div></div>
      <ArrowRight size={18} aria-hidden />
      <div className="next">
        <span className="quiet small">Next piece</span>
        <p><b className={look} data-whole={nth === size}><Emojis text={now.text} /></b><span>{short ? `Piece ${nth} of ${size}, ${nth === size ? "now it's an emoji" : "not an emoji yet"}` : size > 1 ? `Piece ${nth} of ${size}` : `Piece ${at} of ${total}`}</span></p>
      </div>
      <ol className="pieces" aria-label="Pieces of the answer">
        {whole.map((group) => (
          <li key={group.from}>
            <span className={look} data-whole={at >= group.to}><Emojis text={group.text} /></span>
            <div>
              {message.pieces.slice(group.from, group.to).map((piece, index) => {
                const place = group.from + index + 1;
                return <button key={place} type="button" data-written={at >= place} aria-current={at === place ? "step" : undefined} aria-label={`Piece ${place} of ${total}`} data-tip={piece} data-tip-always onClick={() => onMove(place)} />;
              })}
            </div>
          </li>
        ))}
      </ol>
      <div className="turns-by"><Button disabled={at === 1} onClick={() => onMove(at - 1)}>Back</Button><Button disabled={at === total} onClick={() => onMove(at + 1)}>Next piece</Button><span className="quiet num">{at} of {total}</span></div>
    </div>
  );
}

function LooksBack({ blocks, message }: { blocks: InsideBlocks; message?: Told }) {
  const used = message?.prompt_tokens ?? null;
  const same = used !== null && blocks.window !== null && used + message!.pieces.length <= blocks.window;
  return (
    <div className="back">
      <h3>What a block can look back at</h3>
      <dl>
        {kindsIn(blocks).map(([kind, amount]) => {
          const reach = looksBack(kind, blocks);
          return <div key={kind}><dt>{KIND_NAMES[kind]}<span className="side-note num">{plural(amount, "block")}</span></dt><dd><i style={{ width: `max(3px, ${Math.min(1, (reach ?? SHOWN_TOKENS) / SHOWN_TOKENS) * 100}%)` }} /></dd><dd className="num">{reach === null ? "Everything before it" : `${count(reach)} pieces`}</dd></div>;
        })}
      </dl>
      <p className="quiet small">To scale, for a text of {SHOWN_TOKENS} pieces.{used !== null && ` This message has ${used}, instruction included${same ? ", so local and global attention see the same thing here" : ""}.`}</p>
    </div>
  );
}

export function Writes({ shown, blocks }: { shown: InsideShown[]; blocks: InsideBlocks }) {
  const { short } = useCase();
  const told = shown.filter((message): message is Told => Boolean(message.pieces?.length));
  const [chosen, setChosen] = useState(() => Math.max(0, told.findIndex((message) => message.pieces.length === USUAL_PIECES)));
  const message = told[chosen];
  const [at, setAt] = useState(() => Math.min(USUAL_PLACE, message?.pieces.length ?? 0));
  if (!message) return <section className="section writes" aria-label="How it reads a text"><LooksBack blocks={blocks} /></section>;
  const sizes = told.flatMap((entry) => writtenIn(entry.pieces).map((group) => group.to - group.from));
  const [least, most] = [Math.min(...sizes), Math.max(...sizes)];
  return (
    <section className="section writes" aria-labelledby="writes">
      <header className="section-head"><h2 id="writes">How it writes an answer</h2><Picker label="Message" value={String(chosen)} onChange={(value) => { setChosen(Number(value)); setAt(1); }} options={told.map((entry, index) => ({ value: String(index), label: entry.question }))} /></header>
      <p className="quiet">It writes in small pieces, called tokens. {short && `In these answers, one emoji takes ${least === most ? least : `${least} to ${most}`}. `}After each piece, it goes through its {blocks.kinds.length} blocks again to choose the next.</p>
      <Loop message={message} blocks={blocks} at={at} onMove={setAt} />
      <LooksBack blocks={blocks} message={message} />
    </section>
  );
}
