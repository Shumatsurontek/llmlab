import type { Keep, MethodId, Settings } from "./types";

export const usd = (value: number, digits = 2) =>
  value > 0 && value < 0.005 && digits === 2 ? "under $0.01" : `$${value.toFixed(digits)}`;

/** A limit, without cents when it has none. */
export const limitUsd = (value: number) => usd(value, Number.isInteger(value) ? 0 : 2);

export const percent = (value: number) => `${Math.round(value * 100)}%`;

export const count = (value: number) => value.toLocaleString("en-US");

export function duration(seconds: number): string {
  if (seconds < 1) return "under 1 s";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} min ${String(Math.round(seconds % 60)).padStart(2, "0")} s`;
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} min`;
}

export const minutes = (seconds: number) =>
  seconds < 60 ? `${Math.round(seconds)} s` : `${Math.max(1, Math.round(seconds / 60))} min`;

export const day = (iso: string) =>
  new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

export const size = (bytes: number) =>
  bytes < 1_000_000 ? `${count(bytes)} bytes` : bytes < 1e9 ? `${(bytes / 1e6).toFixed(0)} MB` : `${(bytes / 1e9).toFixed(1)} GB`;

export const SETTING_LABELS: Record<keyof Settings, string> = {
  method: "Method",
  epochs: "Passes over the examples",
  learning_rate: "Learning rate",
  lora_rank: "LoRA rank",
  batch_size: "Batch size",
  noise: "Noise",
  seed: "Seed",
  gpu: "Machine",
  keep: "Step kept",
};

export const KEEP_LABELS: Record<Keep, string> = { lowest_validation_loss: "Lowest validation loss", last_step: "Last step" };

export const METHOD_NAMES: Record<MethodId, string> = { lora: "LoRA", loraplus: "LoRA+", dora: "DoRA", qlora: "QLoRA", full: "Full fine-tuning" };

export const settingValue = (value: string | number) =>
  value in METHOD_NAMES ? METHOD_NAMES[value as MethodId] : value in KEEP_LABELS ? KEEP_LABELS[value as Keep] : typeof value === "number" && value > 0 && value < 0.01 ? value.toFixed(5).replace(/0+$/, "") : String(value);

export const shortModel = (id: string) => id.split("/").at(-1) ?? id;

/** Seconds with one decimal under ten, because a fast model answers a whole test in two or three. */
export const speed = (seconds: number) => (seconds < 10 ? `${seconds.toFixed(1)} s` : duration(seconds));

/** Memory with one decimal under ten. An estimate always says "about". */
export const memory = (gb: number, measured = true) => `${measured ? "" : "about "}${gb.toFixed(gb < 10 ? 1 : 0)} GB`;

export const plural = (value: number, one: string, many = `${one}s`) => `${count(value)} ${value === 1 ? one : many}`;

/** The first sentence of a text, then the rest. */
export function firstSentence(text: string): [string, string] {
  const end = text.search(/[.!?](\s|$)/);
  return end < 0 ? [text, ""] : [text.slice(0, end + 1), text.slice(end + 1).trim()];
}

/** 4, 5, 6 and 9 as "4 to 6, 9". */
export function spans(numbers: number[]): string {
  const groups: number[][] = [];
  for (const value of numbers.toSorted((a, b) => a - b)) {
    const open = groups.at(-1);
    if (open && open.at(-1) === value - 1) open.push(value);
    else groups.push([value]);
  }
  return groups.map((group) => (group.length > 1 ? `${group[0]} to ${group.at(-1)}` : `${group[0]}`)).join(", ");
}

/** The time of a whole test divided by its questions. The Mac answers four at a time. */
export const perAnswer = (seconds: number, questions: number) => `${(seconds / questions).toFixed(2)} s`;

export const exact = (value: number) => `${(value * 100).toFixed(1)}%`;
export const upper = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
export const lower = (text: string) => text.charAt(0).toLowerCase() + text.slice(1);
export const date = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
/** A sentence written by Claude, with exactly one full stop. */
export const ended = (text: string) => (/[.!?]$/.test(text.trim()) ? text.trim() : `${text.trim()}.`);
export const ordinal = (value: number) => `${value}${["th", "st", "nd", "rd"][value] ?? "th"} version`;

/** The gap, in points, that a test of this size shows 8 times in 10, when two versions differ on one answer in three. */
export const gapSeen = (messages: number) => Math.round((2.8 * Math.sqrt(1 / 3 / messages)) * 100);
