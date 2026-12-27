import { count, plural } from "@/lib/format";
import { KIND_NAMES, kindsIn, looksBack, SHOWN_TOKENS } from "@/lib/inside";
import type { InsideBlocks, InsideShown } from "@/lib/types";

/** How far back each kind of block reads, to scale, with one real message as the example. */
export function LooksBack({ shown, blocks }: { shown: InsideShown[]; blocks: InsideBlocks }) {
  const message = shown.find((entry) => entry.pieces && entry.prompt_tokens);
  const used = message ? message.prompt_tokens! + message.pieces!.length : null;
  const same = used !== null && blocks.window !== null && used <= blocks.window;
  return (
    <section className="section back" aria-labelledby="back">
      <h2 id="back">What a block can look back at</h2>
      <dl>
        {kindsIn(blocks).map(([kind, amount]) => {
          const reach = looksBack(kind, blocks);
          return <div key={kind}><dt>{KIND_NAMES[kind]}<span className="side-note num">{plural(amount, "block")}</span></dt><dd><i style={{ width: `max(3px, ${Math.min(1, (reach ?? SHOWN_TOKENS) / SHOWN_TOKENS) * 100}%)` }} /></dd><dd className="num">{reach === null ? "Everything before it" : `${count(reach)} pieces`}</dd></div>;
        })}
      </dl>
      <p className="quiet small">To scale, for a text of {SHOWN_TOKENS} pieces.{message && ` "${message.question}" and its answer take ${used}, with all that comes before${same ? ", so local and global attention see the same thing here" : ""}.`}</p>
    </section>
  );
}
