"use client";

import { useEffect, useRef, useState } from "react";
import { useLook } from "@/components/painting";
import { isBlue } from "@/lib/by-type";
import { reveal } from "@/lib/paint";
import { hillAt, type Landscape, paintHills, paintSun, peakOf, save, saved } from "@/lib/hills";
import { useWidth } from "@/lib/use-width";

const SCALES = { wide: 1, phone: 0.7, small: 0.42 };
const PHONE = 800;
const SUN = 96;
const SUN_ABOVE = 0.76;
const LEAST_TOP = 4;
const REVEAL_MS = 420;
const kept = new Map<string, HTMLCanvasElement>();
const MOST_KEPT = 40;

const asCanvas = (picture: ImageBitmap) => {
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [picture.width, picture.height];
  canvas.getContext("2d")!.drawImage(picture, 0, 0);
  picture.close();
  return canvas;
};

/** From memory, else from an earlier visit, else painted now. It is saved once. */
async function landscape(scene: Landscape): Promise<{ painting: HTMLCanvasElement; fresh: boolean }> {
  const key = JSON.stringify(scene);
  const known = kept.get(key);
  if (known) return { painting: known, fresh: false };
  const before = await saved(scene).catch(() => null);
  const painting = before ? asCanvas(before) : paintHills(scene);
  if (!before) void save(scene, painting).catch(() => 0);
  kept.set(key, painting);
  if (kept.size > MOST_KEPT) kept.delete(kept.keys().next().value!);
  return { painting, fresh: !before };
}

/** Draws the counts in a canvas that keeps its size from the styles. `slow` uncovers a new painting from the left. */
function usePainting(values: number[], seed: number, small: boolean, slow: boolean, names?: string[], whole?: number[]) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const look = useLook();
  const [size, setSize] = useState("");
  const counts = values.join();
  const parts = whole?.join() ?? "";
  const blues = names?.map((name) => Number(isBlue(name))).join("") ?? "";
  useEffect(() => {
    const target = canvas.current;
    if (!target) return;
    const measure = () => setSize(`${target.clientWidth} ${target.clientHeight} ${window.devicePixelRatio || 1}`);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(target);
    return () => observer.disconnect();
  }, [look]);
  useEffect(() => {
    const [width = 0, height = 0, ratio = 1] = size.split(" ").map(Number);
    if (!canvas.current || !look || !counts || !width || !height) return;
    let [current, frame] = [true, 0];
    const scale = small ? SCALES.small : width < PHONE ? SCALES.phone : SCALES.wide;
    void landscape({ values: counts.split(",").map(Number), ...(parts && { whole: parts.split(",").map(Number) }), ...(blues && { blue: [...blues].map((one) => one === "1") }), width, height, look, scale, seed, ratio }).then(({ painting, fresh }) => {
      if (!current || !canvas.current) return;
      const still = !slow || !fresh || matchMedia("(prefers-reduced-motion: reduce)").matches;
      const began = performance.now();
      const step = () => {
        const part = still ? 1 : Math.min(1, (performance.now() - began) / REVEAL_MS);
        if (canvas.current) reveal(canvas.current, painting, part, seed, ratio);
        if (part < 1) frame = requestAnimationFrame(step);
      };
      step();
    });
    return () => { current = false; cancelAnimationFrame(frame); };
  }, [size, look, counts, parts, blues, seed, small, slow]);
  return { canvas, look };
}

/** A small landscape beside a dataset, one hill for each type of answer. */
export function Vista({ values, seed }: { values: number[]; seed: number }) {
  const { canvas, look } = usePainting(values, seed, true, false);
  return look ? <canvas ref={canvas} className="vista" aria-hidden /> : null;
}

/** The wide landscape. The sun stands over the hill that is chosen, and a click on a hill chooses it. With `whole`, each hill is the part of it that is kept. */
export function Hills({ values, whole, names, seed, at, onPick }: { values: number[]; whole?: number[]; names: string[]; seed: number; at: number; onPick: (at: number) => void }) {
  const { canvas, look } = usePainting(values, seed, false, !whole, names, whole);
  const tops = whole ?? values;
  const sun = useRef<HTMLCanvasElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  useEffect(() => {
    if (!sun.current || !look) return;
    const ratio = window.devicePixelRatio || 1;
    reveal(sun.current, paintSun(SUN, look, ratio), 1, 1, ratio);
  }, [look]);
  const height = canvas.current?.clientHeight ?? 0;
  const place = at < 0 ? undefined : { left: ((at + 0.5) / values.length) * width - SUN / 2, top: Math.max(LEAST_TOP, peakOf(tops[at]!, Math.max(1, ...tops), height) - SUN * SUN_ABOVE) };
  return (
    <div ref={box} className="hills-box">
      {look && <canvas ref={canvas} className="hills" aria-hidden onClick={(event) => onPick(hillAt(event.nativeEvent.offsetX, event.currentTarget.clientWidth, values.length))} />}
      {look && <canvas ref={sun} className="sun" aria-hidden hidden={at < 0} style={place} />}
    </div>
  );
}
