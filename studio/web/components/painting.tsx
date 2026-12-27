"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { curveOf, loadMetrics, type Curve } from "@/lib/curves";
import { canPaint, paint, reveal } from "@/lib/paint";
import type { Metric } from "@/lib/types";
import type { Look } from "@/theme/palettes";

const DARK = "(prefers-color-scheme: dark)";
const REDRAW_STEPS = 5;
const MOST_KEPT = 40;
const kept = new Map<string, HTMLCanvasElement>();

function watch(changed: () => void) {
  const observer = new MutationObserver(changed);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "data-painting"] });
  const system = matchMedia(DARK);
  system.addEventListener("change", changed);
  return () => { observer.disconnect(); system.removeEventListener("change", changed); };
}
function lookNow(): Look | "" {
  const root = document.documentElement;
  if (Number(getComputedStyle(root).getPropertyValue("--painting")) === 0) return "";
  const theme = root.dataset.theme;
  return theme === "system" ? (matchMedia(DARK).matches ? "dark" : "light") : theme === "light" ? "light" : "dark";
}
/** Empty when the painting is switched off: nothing is drawn then. */
export const useLook = () => useSyncExternalStore(watch, lookNow, () => "" as const);

type Kind = "band" | "scene" | "thumb";
const SCALES: Record<Kind, number> = { scene: 0.7, band: 0.55, thumb: 0.32 };

type Props = { kind: Kind; curve: Curve | null; total: number; seed: number; sun: number | null; part?: number };
export function Painting({ kind, curve, total, seed, sun, part = 1 }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const look = useLook();
  const [size, setSize] = useState("");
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
    if (!canvas.current || !look || !curve || !canPaint(curve, total) || width === 0 || height === 0) return;
    const key = [kind, look, size, seed, total, sun, curve.checks.length, Math.floor(curve.steps.length / REDRAW_STEPS), curve.steps[0]?.loss].join();
    let full = kept.get(key);
    if (!full) {
      full = paint({ curve, total, seed, sun, width, height, look, scale: SCALES[kind], ratio });
      kept.set(key, full);
      if (kept.size > MOST_KEPT) kept.delete(kept.keys().next().value!);
    }
    reveal(canvas.current, full, part, seed + 10, ratio);
  }, [kind, look, size, curve, total, seed, sun, part]);
  return look ? <canvas ref={canvas} className={kind === "thumb" ? "thumb" : undefined} aria-hidden /> : null;
}

const loaded = new Map<string, Promise<Metric[]>>();
const none: { curve: Curve | null } = { curve: null };

/** The curve of a version. It is asked for once, and again at each `beat` while the training goes on. */
export function useCurve(pipeline: string | undefined, loop: number | undefined, beat?: unknown): Curve | null {
  const [found, setFound] = useState(none);
  useEffect(() => {
    if (!pipeline || !loop) return setFound(none);
    let current = true;
    const key = `${pipeline} ${loop}`;
    const request = beat === undefined && loaded.has(key) ? loaded.get(key)! : loadMetrics(pipeline, loop);
    if (beat === undefined) loaded.set(key, request);
    request.then((metrics) => current && setFound({ curve: curveOf(metrics) })).catch(() => loaded.delete(key));
    return () => { current = false; };
  }, [pipeline, loop, beat]);
  return found.curve;
}

type Made = { pipeline_id?: string; loop?: number; version?: number; kept_step?: number; steps?: number };
/** A version drawn from its own curve, small, beside its name. */
export function Thumb({ version }: { version: Made }) {
  const curve = useCurve(version.pipeline_id, version.loop);
  return <Painting kind="thumb" curve={curve} total={version.steps ?? 0} seed={version.version ?? 1} sun={version.kept_step ?? null} />;
}
/** The version in training: its landscape grows with the steps. */
export function LiveThumb({ pipeline, loop, version, beat }: { pipeline: string; loop: number; version: number; beat: unknown }) {
  const curve = useCurve(pipeline, loop, beat);
  const last = curve?.steps.at(-1);
  return <Painting kind="thumb" curve={curve} total={last?.total ?? 0} seed={version} sun={null} part={last ? last.step / last.total : 0} />;
}
