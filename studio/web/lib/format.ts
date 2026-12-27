import type { Keep, MethodId, Plan, Project, Region, Setting, StepStatus } from "./types";

export const usd = (value: number, digits = 2) =>
  value > 0 && value < 0.005 && digits === 2 ? "under $0.01" : `$${value.toFixed(digits)}`;

/** A limit, without cents when it has none. */
export const limitUsd = (value: number) => usd(value, Number.isInteger(value) ? 0 : 2);

/** What a run can cost, while the price waits for a yes. Afterwards the amounts of that day are old, so only a limit that was approved is told. */
export function moneyOf({ worst_usd: most, spent_usd: spent, budget_usd: budget }: Pick<Plan, "worst_usd" | "spent_usd" | "budget_usd">, status: StepStatus, simulated: boolean): string {
  if (most === 0) return "Nothing to pay.";
  if (status !== "waiting") return status === "done" ? `The limit you approved was ${usd(most)}.` : "";
  return `It stops by itself before ${usd(most)}. You have spent ${usd(spent)} of ${limitUsd(budget)}${simulated ? ", in simulated dollars" : ""}.`;
}

export const percent = (value: number) => `${Math.round(value * 100)}%`;

const LIMIT_DECIMALS = [0, 1, 2];
/** A gap in points, without its sign. One that would read as zero keeps the decimals that show it isn't. */
export const inPoints = (share: number) => LIMIT_DECIMALS.map((digits) => String(Math.round(Math.abs(share) * 100 * 10 ** digits) / 10 ** digits)).find((said) => said !== "0") ?? "0";
export const signed = (share: number) => { const said = inPoints(share); return `${said === "0" ? "" : share > 0 ? "+" : "−"}${said}`; };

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

/** A time limit: whole hours from two hours on. */
export const limitOf = (seconds: number) => (seconds >= 7200 && seconds % 3600 === 0 ? `${seconds / 3600} h` : minutes(seconds));

export const day = (iso: string) =>
  new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

export const size = (bytes: number) =>
  bytes < 1_000 ? `${bytes} bytes` : bytes < 1_000_000 ? `${Math.round(bytes / 1e3)} KB` : bytes < 1e9 ? `${(bytes / 1e6).toFixed(0)} MB` : `${(bytes / 1e9).toFixed(1)} GB`;

export const SETTING_LABELS: Record<Setting, string> = {
  method: "Method",
  epochs: "Passes over the examples",
  learning_rate: "Learning rate",
  lora_rank: "LoRA rank",
  batch_size: "Batch size",
  noise: "Noise",
  seed: "Seed",
  gpu: "Machine",
  keep: "Step kept",
  patience: "Stop early",
  checks: "Checks during training",
  most_minutes: "Time limit",
  region: "Region",
  cores: "Processor cores",
  memory_gb: "Machine memory",
};

export const REGION_NAMES: Record<Region, string> = { any: "Anywhere", us: "United States", eu: "Europe" };

export const KEEP_LABELS: Record<Keep, string> = { lowest_validation_loss: "The best one", last_step: "The last one" };

export const METHOD_NAMES: Record<MethodId, string> = { lora: "LoRA", loraplus: "LoRA+", dora: "DoRA", qlora: "QLoRA", full: "Full fine-tuning" };

/** What happens before a first training. Claude only writes when the use case lets it. */
export const beforeTraining = (project: Pick<Project, "writable" | "stays_here">) =>
  project.writable && !project.stays_here ? "Claude writes examples, you approve them, and you see the price before anything starts." : "You see the price before anything starts.";

export const settingValue = (value: string | number) =>
  value in METHOD_NAMES ? METHOD_NAMES[value as MethodId] : value in KEEP_LABELS ? KEEP_LABELS[value as Keep] : typeof value === "number" && value > 0 && value < 0.01 ? value.toFixed(5).replace(/0+$/, "") : String(value);

/** A setting as a person reads it. Some numbers mean nothing without their name. */
export const settingOf = (key: string, value: string | number): string =>
  key === "patience" ? (Number(value) === 0 ? "Never" : `After ${plural(Number(value), "check")}`)
    : key === "most_minutes" ? (Number(value) === 0 ? "The studio's own" : limitOf(Number(value) * 60))
      : key === "region" ? REGION_NAMES[value as Region]
        : key === "memory_gb" ? `${value} GB`
          : settingValue(value);

/** The name of a model as the server gives it, kept on one line. One that left the list keeps the end of its id. */
export const modelName = (models: { id: string; name: string }[] | undefined, id: string): string =>
  (models?.find((entry) => entry.id === id)?.name ?? id.split("/").at(-1)!).replaceAll(" ", "\u00a0");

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
/** An error of a training. Small ones need a third figure to be told apart. */
export const errorOf = (loss: number) => loss.toFixed(loss < 0.1 ? 3 : 2);
export const perAnswer = (seconds: number, questions: number) => `${(seconds / questions).toFixed(2)} s`;

export const exact = (value: number) => `${(value * 100).toFixed(1)}%`;
export const upper = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const ACRONYM = /^\p{Lu}{2}/u;
export const lower = (text: string) => (ACRONYM.test(text) ? text : text.charAt(0).toLowerCase() + text.slice(1));
export const date = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
/** A sentence written by Claude, with exactly one full stop. */
export const ended = (text: string) => (/[.!?]$/.test(text.trim()) ? text.trim() : `${text.trim()}.`);
export const ordinal = (value: number) => `${value}${["th", "st", "nd", "rd"][value] ?? "th"} version`;

/** The gap, in points, that a test of this size shows 8 times in 10, when two versions differ on one answer in three. */
export const gapSeen = (messages: number) => Math.round((2.8 * Math.sqrt(1 / 3 / messages)) * 100);
