"use client";

import { useEffect, useRef } from "react";
import { Animal } from "@/components/squirrel";
import { useLook } from "@/components/painting";
import { WAYS } from "@/lib/conversation";
import type { Spot } from "@/lib/gather";
import { meadow, sun } from "@/lib/meadow";
import type { TalkAgent } from "@/lib/types";
import { useNarrow } from "@/lib/use-narrow";
import { useWidth } from "@/lib/use-width";
import type { Look } from "@/theme/palettes";

const BAND_SEED = 41;
const [SUN, SMALL_SUN] = [84, 54];

function Painted({ name, seed, draw }: { name?: string; seed: number; draw: (width: number, height: number, look: Look) => HTMLCanvasElement }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const look = useLook();
  const width = useWidth(canvas);
  useEffect(() => {
    const target = canvas.current!;
    if (!look || target.clientWidth === 0 || target.clientHeight === 0) return;
    const made = draw(target.clientWidth, target.clientHeight, look);
    target.width = made.width;
    target.height = made.height;
    target.getContext("2d")!.drawImage(made, 0, 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [look, width, seed]);
  return <canvas ref={canvas} className={name} aria-hidden />;
}

export const Meadow = ({ name, seed = BAND_SEED }: { name?: string; seed?: number }) => <Painted name={name} seed={seed} draw={(width, height, look) => meadow(width, height, look, seed)} />;

export type Carried = { agent: Pick<TalkAgent, "id" | "name" | "animal" | "color">; at: number | null } | null;
type Places = { spots: (Spot | null)[]; speaker: number | null; carried: Carried; talking: boolean; still: boolean; asking: string; onAgent: (id: string) => void; onBring: () => void; say: React.ReactNode; children?: React.ReactNode };

const wayOf = ({ agent, soon, next }: Spot) => (next ? `Then ${next.agent.name}` : soon === "joins" ? "Joins next" : soon === "leaves" ? "Leaves next" : WAYS[agent.way]);
const outOf = ({ soon }: Spot, asking: string) => (asking ? "This one" : soon === "joins" ? "Not now" : soon === "leaves" ? "Keep" : "Take out");

/** The meadow, with its four places. The sun is above the one who speaks. An agent stays where it was put, before
 *  and during the conversation. */
export function Stage({ spots, speaker, carried, talking, still, asking, onAgent, onBring, say, children }: Places) {
  const size = useNarrow() ? SMALL_SUN : SUN;
  return (
    <div className="stage" data-dragging={carried !== null} data-asks={asking !== ""}>
      <Meadow name="scene" />
      <span className="sun" data-up={speaker !== null} style={speaker === null ? undefined : { left: `calc(${((speaker + 0.5) / spots.length) * 100}% - var(--sun) / 2)` }}><Painted key={size} seed={size} draw={(width, _, look) => sun(width, look)} /></span>
      <ul className="places" aria-label="In the meadow">
        {spots.map((spot, at) => {
          const lands = carried?.at === at;
          const isIn = spots.some((one) => one?.agent.id === carried?.agent.id);
          return (
            <li key={at} data-at={at} data-taken={spot !== null} data-soon={spot?.soon || undefined} data-speaks={at === speaker} data-landing={lands || undefined} data-yields={(lands && spot !== null && !isIn) || undefined} data-lifted={(spot !== null && spot.agent.id === carried?.agent.id) || undefined}>
              <i className="ring" />
              {lands && spot === null && <span className="shade"><Animal name={carried.agent.animal} color={carried.agent.color} size={76} /></span>}
              {spot ? (
                <button type="button" className="sitter" disabled={still} data-agent={still ? undefined : spot.agent.id} data-key={`sitter ${spot.agent.id}`} aria-label={asking ? `${spot.agent.name}, make room for ${asking}` : `${spot.agent.name}, ${wayOf(spot)}${still ? "" : `. ${outOf(spot, asking)}`}`} onClick={() => onAgent(spot.agent.id)}>
                  <Animal name={spot.agent.animal} color={spot.agent.color} size={76} /><b>{spot.agent.name}</b><span className="seat-way">{wayOf(spot)}</span><span className="seat-out">{outOf(spot, asking)}</span>
                </button>
              ) : talking && !still && <button type="button" className="bring" aria-label="Bring someone in" onClick={onBring}>+</button>}
              {spot?.next && <button type="button" className="next" disabled={still} data-agent={still ? undefined : spot.next.agent.id} data-key={`sitter ${spot.next.agent.id}`} aria-label={asking ? `${spot.next.agent.name}, make room for ${asking}` : `${spot.next.agent.name}, waits for this place. Not now`} onClick={() => onAgent(spot.next!.agent.id)}><Animal name={spot.next.agent.animal} color={spot.next.agent.color} size={44} /></button>}
            </li>
          );
        })}
        {children}
      </ul>
      <p className="say" role="status">{say}</p>
    </div>
  );
}
