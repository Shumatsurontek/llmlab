"use client";

import { useEffect, useRef, useState } from "react";

const TURN_MS = 1_400;
/** The share of a turn when the last piece has joined the text, then when the text has gone through every block. */
const [JOINED, THROUGH] = [0.24, 0.8];

/** `front` counts the blocks already run. `travel` is how far the last piece is on its way back to the text. */
export type Turn = { step: number; whole: boolean; front: number; travel: number | null; landed: boolean; playing: boolean };

export function useStill(): boolean {
  const [still, setStill] = useState(false);
  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const read = () => setStill(query.matches);
    read();
    query.addEventListener("change", read);
    return () => query.removeEventListener("change", read);
  }, []);
  return still;
}

/** Plays an answer one piece at a time: each turn runs through every block again. */
export function useTurns(steps: number, blocks: number, still: boolean) {
  const frame = useRef(0);
  const rest = (step: number, whole: boolean): Turn => ({ step, whole, front: blocks, travel: null, landed: true, playing: false });
  const [turn, setTurn] = useState(() => rest(1, true));
  useEffect(() => () => cancelAnimationFrame(frame.current), []);
  const settle = (step: number) => {
    cancelAnimationFrame(frame.current);
    setTurn(rest(step, step === steps));
  };
  const run = (step: number, playing: boolean, then: () => void) => {
    const began = performance.now();
    const from = step === 1 ? JOINED : 0;
    cancelAnimationFrame(frame.current);
    const draw = (time: number) => {
      const done = from + Math.max(0, time - began) / TURN_MS;
      if (done >= 1) return then();
      const joining = done < JOINED;
      setTurn({ step, whole: false, front: joining ? 0 : Math.min(blocks, Math.floor(((done - JOINED) / (THROUGH - JOINED)) * blocks) + 1), travel: joining ? done / JOINED : null, landed: done >= THROUGH, playing });
      frame.current = requestAnimationFrame(draw);
    };
    frame.current = requestAnimationFrame(draw);
  };
  const go = (step: number) => run(step, true, () => (step >= steps ? settle(steps) : go(step + 1)));
  return {
    turn,
    play: () => go(turn.whole || turn.step === steps ? 1 : turn.step),
    pause: () => settle(turn.step),
    back: () => settle(Math.max(1, turn.step - 1)),
    next: () => { const step = Math.min(steps, turn.step + 1); if (still) settle(step); else run(step, false, () => settle(step)); },
  };
}
