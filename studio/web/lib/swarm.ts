import type { AnimalName } from "@/components/squirrel";
import { hasWords } from "./emoji";
import { count, plural } from "./format";
import type { Swarm, SwarmFact, SwarmMessage, SwarmSettings, SwarmStart } from "./types";

export const ANIMALS: AnimalName[] = ["hare", "owl", "hedgehog", "bird"];
const LONG_SECONDS = 95;

/** A rough time, because each message takes longer as the thread grows. */
export function aboutTime(seconds: number): string {
  return seconds < LONG_SECONDS ? `${Math.max(1, Math.ceil(seconds / 10)) * 10} s` : `${Math.round(seconds / 60)} min`;
}
export const secondsOf = (start: SwarmStart, models: number, settings: SwarmSettings) =>
  models * (start.pace.load_seconds + settings.rounds * settings.times * start.pace.message_seconds);

export const threadOf = (settings: SwarmSettings) =>
  `${settings.rounds} rounds, ${settings.order} order, freedom ${settings.freedom}, ${plural(settings.times, "time")}`;

export const inProgress = (swarm: Pick<Swarm, "status">) => swarm.status === "waiting" || swarm.status === "running";

/** Who speaks next. With a mixed order nobody can tell before the message comes. */
export function writingNow(swarm: Swarm): number | null {
  if (swarm.status !== "running" || swarm.settings.order !== "same" || swarm.phase.startsWith("Loading")) return null;
  return swarm.said % swarm.seats.length;
}

/** The sentence at the top. The studio writes the one of a finished swarm. */
export function topOf(swarm: Swarm): [string, string] {
  const said = `${count(swarm.said)} of ${plural(swarm.total, "message")}`;
  const each = swarm.settings.rounds * swarm.seats.length;
  if (swarm.status === "waiting") return ["It starts in a moment", "Free on this Mac."];
  if (swarm.status === "running") {
    if (swarm.said === 0) return ["Getting the models ready", `${swarm.phase || "Starting"}. Free on this Mac.`];
    const next = writingNow(swarm);
    const thread = Math.min(swarm.settings.times, Math.floor(swarm.said / each) + 1);
    return [`Thread ${thread} of ${swarm.settings.times}`, `${said}.${next === null ? "" : ` ${swarm.seats[next]!.label} is writing.`} Free on this Mac.`];
  }
  if (swarm.status === "stopped") return [swarm.said ? `Stopped after ${said}` : "Stopped before the first message", `${swarm.reason}${swarm.said ? " The messages before are kept." : ""}`];
  return [swarm.title, swarm.line];
}

export function signOf(message: SwarmMessage, unit: Swarm["unit"]): { text: string; wrong: boolean } | null {
  if (!message.text.trim()) return { text: "Empty", wrong: true };
  if (!message.finished) return { text: "Cut", wrong: true };
  if (!message.kept) return { text: unit === "emoji" ? "Not only emoji" : "Not the agreed form", wrong: true };
  return message.repeats ? { text: "Repeats", wrong: false } : null;
}
export const isEmoji = (text: string) => text.trim() !== "" && !hasWords(text);

export type End = { seat: number; round: number; left: number };
/** The end of each line, from the highest to the lowest. */
export function endsOf(facts: SwarmFact[]): End[] {
  const ends = facts.flatMap((fact, seat) => {
    const left = fact.left.at(-1);
    return left === undefined ? [] : [{ seat, round: fact.left.length - 1, left }];
  });
  return ends.toSorted((a, b) => b.left - a.left || a.seat - b.seat);
}
