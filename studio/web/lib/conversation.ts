import type { AgentWay, ConversationState, Steered, TalkAgent, TalkLimits, TalkMessage } from "./types";

export const NEAR_THE_LIMIT = 10;
const THINK_SECONDS = 1.1;
const REST_SECONDS = 0.9;
const letters = new Intl.Segmenter("en", { granularity: "grapheme" });

export const WAYS: Record<AgentWay, string> = { words: "Words", emoji: "Only emoji", tool_call: "Actions", label: "Labels" };

/** What shows one after the other: words with the space after them, emoji, or a whole call. */
export function pieces(way: AgentWay, text: string): string[] {
  if (way === "emoji") return [...letters.segment(text)].map(({ segment }) => segment);
  return way === "words" ? (text.match(/\S+\s*/g) ?? []) : [text];
}

/** How many pieces of a message have shown at `now`, in seconds. A stop already cut the last one where it was. */
export function shownAt(message: TalkMessage, total: number, now: number): number {
  if (message.ending === "stopped" || message.seconds <= 0) return total;
  return Math.max(0, Math.min(total, Math.floor(((now - message.at) / message.seconds) * total) + 1));
}
export const isWhole = (message: TalkMessage, now: number) => message.ending === "stopped" || now >= message.at + message.seconds;

/** What arrives replaces what was known from the same place on. A pause or a stop can also take the last message back. */
export function merged<Said extends TalkMessage>(known: Said[], news: Said[], said: number): Said[] {
  const first = news[0]?.place ?? Infinity;
  return [...known.filter((message) => message.place < first), ...news].filter((message) => message.place < said);
}

export const isLive = (state: Pick<ConversationState, "status">) => state.status === "waiting" || state.status === "running";

export type Moment = { messages: TalkMessage[]; writing: { seat: number; to: number | null; answers: number | null; place: number } | null };

/** A conversation played again from `start`, with the same pace as the first time. */
export function played(messages: TalkMessage[], start: number, now: number): Moment & { over: boolean } {
  const seen: TalkMessage[] = [];
  let begin = start;
  for (const message of messages) {
    if (now < begin) return { messages: seen, writing: null, over: false };
    const at = begin + THINK_SECONDS;
    if (now < at) return { messages: seen, writing: message, over: false };
    seen.push({ ...message, at });
    begin = at + message.seconds + REST_SECONDS;
  }
  return { messages: seen, writing: null, over: now >= begin };
}

/** Who speaks at this moment: whoever thinks, or whoever has words still to come. */
export function speakerOf({ messages, writing }: Moment, now: number): number | null {
  const last = messages.at(-1);
  if (last && !isWhole(last, now)) return last.seat;
  return writing && writing.place >= messages.length ? writing.seat : null;
}

const QUOTE_AFTER = 4;
/** A recent message is only named by who said it. An older one is quoted, because it has left the screen. */
export const isFar = (message: Pick<TalkMessage, "place" | "answers">) => message.answers !== null && message.answers < message.place - QUOTE_AFTER;

export type Call = { tool: string; values: [string, string][] };
export function callOf(text: string): Call | null {
  try {
    const { tool, arguments: values } = JSON.parse(text) as { tool: string; arguments: Record<string, unknown> };
    return { tool, values: Object.entries(values).map(([name, value]) => [name, String(value)]) };
  } catch {
    return null;
  }
}
export const inOneLine = (way: AgentWay, text: string) => {
  const call = way === "tool_call" ? callOf(text) : null;
  return call ? `${call.tool}(${call.values.map(([name, value]) => `${name}: ${value}`).join(", ")})` : text;
};

const REASONS: Record<string, string> = {
  repeat: "repeated something already said", loop: "went in circles", form: "wasn't in the form it was trained for", empty: "was empty",
  machine: "spoke as an AI, out of character", note: "repeated the studio's instruction",
};

const refusedIn = (message: Steered) => message.refused.filter((one) => one.why !== "nothing");
/** How many times a message was written before one was kept, that one included. */
export const triesOf = (message: Steered) => refusedIn(message).length + 1;

/** Everything that the studio did to a message before it was shown, in sentences. */
export function steeringOf(message: TalkMessage & Steered, agents: TalkAgent[]): { told: string; turn: string; refused: { text: string; why: string }[] } {
  const agent = agents[message.seat]!;
  const { name } = agent;
  const turn = {
    named: `${name} had just been named, so ${name} spoke next.`, "left out": `${name} hadn't spoken for a while, so it was ${name}'s turn.`,
    waited: `The studio drew ${name}, with better odds for whoever had waited longest.`, opens: `The studio drew ${name} to open.`,
  }[message.chosen] ?? "";
  const first = message.note === "ask" ? " It also wrote the first word, the name." : "";
  const told = agent.way !== "words" ? `The studio gave no instruction. ${name} only read the message it answers.` : message.told ? `The studio told ${name}: “${message.told}”${first}` : "";
  const refused = refusedIn(message).map((one) => ({ text: inOneLine(agents[one.seat]!.way, one.text), why: `${agents[one.seat]!.name} ${REASONS[one.why] ?? "was refused"}` }));
  return { told, turn, refused };
}

type Palette = { colors: string[]; close_colors: [string, string][] };
/** A group where nobody looks like somebody else: no color twice, and no two close ones on the same animal. Each
 *  keeps its own color when that leaves one for the others. */
export function apart<Worn extends { animal: string; color: string }>(group: Worn[], { colors, close_colors }: Palette): Worn[] {
  const close = (one: string, two: string) => close_colors.some((pair) => pair.includes(one) && pair.includes(two));
  const settle = (settled: Worn[]): Worn[] | null => {
    const agent = group[settled.length];
    if (!agent) return settled;
    for (const color of new Set([agent.color, ...colors])) {
      if (settled.some((other) => other.color === color || (other.animal === agent.animal && close(other.color, color)))) continue;
      const found = settle([...settled, color === agent.color ? agent : { ...agent, color }]);
      if (found) return found;
    }
    return null;
  };
  return settle([]) ?? group;
}

/** What to say about a group before it starts. It never forbids one that is only silent. */
export function aboutGroup(group: Pick<TalkAgent, "way" | "memory_gb">[], limits: TalkLimits, freeGb: number | null): { text: string; stops: boolean } {
  if (group.length < limits.fewest) return { text: group.length ? "Choose one more." : "Choose at least two.", stops: true };
  const needed = group.reduce((sum, agent) => sum + (agent.memory_gb ?? 0), 0);
  if (freeGb !== null && needed > freeGb) return { text: `Together they need ${needed.toFixed(1)} GB of memory and this Mac has ${freeGb.toFixed(1)} GB free. Choose fewer or smaller agents, or close other apps.`, stops: true };
  const ways = new Set(group.map((agent) => agent.way));
  if (!ways.has("words")) return { text: `Nobody here uses words. Expect ${ways.size > 1 ? "emoji and actions" : ways.has("emoji") ? "only emoji" : ways.has("label") ? "only labels" : "only actions"}, not a discussion.`, stops: false };
  return { text: "", stops: false };
}
