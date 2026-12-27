"use client";

import { useEffect, useRef } from "react";
import { Animal } from "@/components/squirrel";
import { useLook } from "@/components/painting";
import { WAYS } from "@/lib/conversation";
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

/** The agents in their meadow. The sun is above the one who speaks. */
export function Stage({ agents, speaker = null }: { agents: Pick<TalkAgent, "id" | "name" | "animal" | "color" | "way">[]; speaker?: number | null }) {
  const narrow = useNarrow();
  const size = narrow ? SMALL_SUN : SUN;
  return (
    <div className="stage" data-of={agents.length} style={{ "--of": Math.max(1, agents.length) } as React.CSSProperties}>
      <Meadow name="scene" />
      <span className="sun" data-up={speaker !== null} style={speaker === null ? undefined : { left: `calc(${((speaker + 0.5) / agents.length) * 100}% - var(--sun) / 2)` }}><Painted key={size} seed={size} draw={(width, _, look) => sun(width, look)} /></span>
      <ul>
        {agents.map((agent, seat) => <li key={agent.id} data-speaks={seat === speaker}><Animal name={agent.animal} color={agent.color} size={76} /><b>{agent.name}</b><span>{WAYS[agent.way]}</span></li>)}
      </ul>
    </div>
  );
}
