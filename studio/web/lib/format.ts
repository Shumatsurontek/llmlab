import type { Guess } from "./cards";
import type { Keep, MethodId, Plan, Project, Region, Setting, Span, StepStatus } from "./types";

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

/** A step that ended early, stopped or in error. At the price, it means that the version was never trained. */
export const endedEarly = (status: StepStatus) => status === "stopped" || status === "failed";
export function priceTitle(price: StepStatus, training: StepStatus, examples: number, others: number): string {
  if (endedEarly(price)) return "This version was not trained: the run ended at its price";
  if (endedEarly(training)) return `The training on ${count(examples)} examples did not finish`;
  const [said, check] = price !== "done" ? ["Ready to train", " and check on"] : training === "done" ? ["Trained", ", checked on"] : ["Approved to train", " and check on"];
  return `${said} on ${count(examples)} examples${others ? `${check} ${count(others)} others` : ""}`;
}

export const percent = (value: number) => `${Math.round(value * 100)}%`;

const LIMIT_DECIMALS = [0, 1, 2];
/** A gap in points, without its sign. One that would read as zero keeps the decimals that show it isn't. */
export const inPoints = (share: number) => LIMIT_DECIMALS.map((digits) => String(Math.round(Math.abs(share) * 100 * 10 ** digits) / 10 ** digits)).find((said) => said !== "0") ?? "0";
export const signed = (share: number) => { const said = inPoints(share); return `${said === "0" ? "" : share > 0 ? "+" : "−"}${said}`; };

const GAP_MARGIN = 0.1;
/** Two scores and the gap between them, with the fewest decimals that let a reader subtract one from the other, and that keep the gap within a tenth of the real one: 85.5 and 83 are 2.5 apart, not 3. */
export function sideBySide(before: number, after: number, gain: number): { before: string; after: string; gap: string } {
  const at = (share: number, digits: number) => (Math.round(Number((Math.abs(share) * 100 * 10 ** digits).toFixed(6))) / 10 ** digits).toFixed(digits);
  const agrees = (digits: number) => {
    const size = Number(at(gain, digits));
    return Math.abs(Math.abs(Number(at(after, digits)) - Number(at(before, digits))) - size) < 1e-6 && Math.abs(size - Math.abs(gain) * 100) <= GAP_MARGIN * Number(at(gain, LIMIT_DECIMALS.at(-1)!));
  };
  const digits = LIMIT_DECIMALS.find(agrees) ?? LIMIT_DECIMALS.at(-1)!;
  const size = at(gain, digits);
  return { before: `${at(before, digits)}%`, after: `${at(after, digits)}%`, gap: `${Number(size) === 0 ? "" : gain > 0 ? "+" : "−"}${size}` };
}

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

/** The least and the most that some work should take. One figure once it was measured. */
export function lasts({ least, most }: Span): string {
  const [low, high] = [least, most].map((seconds) => (seconds < 7200 ? minutes(seconds) : `${Math.round(seconds / 3600)} h`)) as [string, string];
  if (low === high) return `about ${low}`;
  const [unit, same] = [low.split(" ")[1], high.split(" ")[1]];
  return unit === same ? `${low.split(" ")[0]} to ${high}` : `${low} to ${high}`;
}
export const between = (time: Span): string => { const said = lasts(time); return said.startsWith("about") ? said : `between ${said.replace(" to ", " and ")}`; };
export const spanOf = (plan: { expected_seconds: number; slowest_seconds?: number }): Span => ({ least: plan.expected_seconds, most: plan.slowest_seconds ?? plan.expected_seconds });
/** In a table, where the title of the column says that it is expected. */
export const planned = (time: Span): string => lasts(time).replace("about ", "");

/** A time limit: whole hours from two hours on. */
export const limitOf = (seconds: number) => (seconds >= 7200 && seconds % 3600 === 0 ? `${seconds / 3600} h` : minutes(seconds));

export const day = (iso: string) =>
  new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

/** The size of a public dataset. From a million, the exact number helps nobody. */
export const rowsOf = (rows: number) => (rows < 1e6 ? plural(rows, "row") : `${rows < 1e9 ? `${(rows / 1e6).toFixed(1)} million` : `${(rows / 1e9).toFixed(1)} billion`} rows`);

const [HOUR, DAY] = [3_600_000, 86_400_000];
/** How long ago, in one unit. */
export function since(iso: string, now = Date.now()): string {
  const passed = Math.max(0, now - Date.parse(iso));
  if (passed < HOUR) return "less than an hour ago";
  return passed < DAY ? `${plural(Math.floor(passed / HOUR), "hour")} ago` : `${plural(Math.floor(passed / DAY), "day")} ago`;
}

/** Over a day: only then does a page say when a list was read. */
export const isOld = (iso: string, now = Date.now()) => now - Date.parse(iso) > DAY;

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

/** Said only when an example teaches the earlier answers of its conversation too. */
export function taughtBy(rows: { learned?: number[] }[]): string {
  const earlier = rows.reduce((sum, row) => sum + (row.learned?.length ?? 0), 0);
  return earlier > 0 ? `Each one teaches every answer of its conversation, ${count(rows.length + earlier)} in all. ` : "";
}

type Turn = { role: string; content: string };
/** The first answer that an example teaches, with the message it follows and what came before. */
export function firstTaught({ history, learned, speaker, message, answer }: { history: Turn[]; learned: number[]; speaker?: "tool" | "user"; message: string; answer: string }) {
  const place = learned[0];
  if (place === undefined) return { before: history, message, by: speaker, first: answer };
  const asked = history[place - 1]!;
  return { before: history.slice(0, place - 1), message: asked.content, by: asked.role === "tool" ? "tool" as const : undefined, first: history[place]!.content };
}

const NUMBERED = /\s\d+$/;
/** Types that carry a number, such as "Recipe depth 2", follow it. The others go from the largest to the smallest. */
export const byAmount = (amounts: Record<string, number>): [string, number][] => {
  const rows = Object.entries(amounts);
  return rows.every(([name]) => NUMBERED.test(name)) ? rows.sort(([a], [b]) => a.localeCompare(b, "en", { numeric: true })) : rows.sort((a, b) => b[1] - a[1]);
};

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
type Timed = { timed?: string };
/** A time where the server stopped each answer at its end can't be set beside one of whole answers, and "both" beside nothing. */
export const sameClock = (one: Timed, other: Timed) => (one.timed ?? "") === (other.timed ?? "") && one.timed !== "both";
export const TIMED_APART = "Their times were measured in two ways, so they aren't compared.";
/** After "Score again", a time adds a share of the earlier one to that of the answers asked again. */
export const roughly = ({ about }: { about?: boolean }) => (about ? "about " : "");
export const perAnswer = (one: { seconds: number; about?: boolean }, questions: number) => `${roughly(one)}${(one.seconds / questions).toFixed(2)} s`;

export const exact = (value: number) => `${(value * 100).toFixed(1)}%`;
export const upper = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const PROPER = /^(\p{Lu}{2}|Spider\b)/u;
export const lower = (text: string) => (PROPER.test(text) ? text : text.charAt(0).toLowerCase() + text.slice(1));
export const date = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
/** A sentence written by Claude, with exactly one full stop. */
export const ended = (text: string) => (/[.!?]$/.test(text.trim()) ? text.trim() : `${text.trim()}.`);
export const ordinal = (value: number) => `${value}${["th", "st", "nd", "rd"][value] ?? "th"} version`;

/** The gap, in points, that a test of this size shows 8 times in 10, when two versions differ on one answer in three. */
export const gapSeen = (messages: number) => Math.round((2.8 * Math.sqrt(1 / 3 / messages)) * 100);

/** This Mac trains for 90 minutes at most. The longer limits are for Modal. */
export const HERE_MOST_MINUTES = 90;

export const untriedSaid = (name: string, guess: Guess): string => `The ${name} should take about ${minutes(guess.expected_seconds)}, for about ${usd(guess.expected_usd)} and at most ${usd(guess.worst_usd)}. It is not tried here yet, so this is a guess.`;

/** Why a training can't start as it is, and the ways out that this use case has. */
export function tooLongSaid(here: boolean, guess: Pick<Guess, "expected_seconds">, there: Guess | undefined, untried: (Guess & { name: string }) | undefined): string {
  const needs = `This needs about ${minutes(guess.expected_seconds)}`;
  const limit = here ? `${needs}, and this Mac trains for ${HERE_MOST_MINUTES} min at most.` : `${needs}, more than its limit.`;
  if (here && there) return `${limit} On Modal, it takes about ${minutes(there.expected_seconds)} and costs about ${usd(there.expected_usd)}.`;
  if (untried) return `${limit} ${untriedSaid(untried.name, untried)}`;
  return `${limit} Use fewer passes or ${here ? "fewer examples" : "a longer limit"}.`;
}
const OPENING_CHARS = 60;
/** The first words of a long text, for a button: its whole words that fit, then an ellipsis. */
export function opening(text: string): string {
  const line = text.trim().replace(/\s+/g, " ");
  if (line.length <= OPENING_CHARS) return line;
  const cut = line.slice(0, OPENING_CHARS);
  return `${cut.slice(0, cut.includes(" ") && line[OPENING_CHARS] !== " " ? cut.lastIndexOf(" ") : undefined).trim().replace(/[.,;:!?]+$/, "")}…`;
}
