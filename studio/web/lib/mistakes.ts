import type { CheckRow, Payloads, Pipeline, Step } from "./types";

type Side = { score: number; low: number; high: number };
type Played = Side & { version: number; won: number; calls: number };
type Gap = CheckRow["gap"];
/** What a run that learned from mistakes measured: both versions on the same games and the same questions. */
export type Learned = {
  said: string; games: number; gap: Gap; meaning: CheckRow["meaning"]; sides: { before: Played; after: Played };
  depths: { depth: number; games: number; before: number; after: number }[];
  outside: { id: string; name: string; questions: number; gap: Gap; meaning: CheckRow["meaning"]; before: Side; after: Side }[];
  unmeasured: string[];
};

export const KINDS: Record<string, string> = {
  invalid: "A call the game can't read", refused: "A call the game refused",
  "finished too early": "Finished too early", "spent what it needed": "Spent a part it still needed",
};

/** The games first, then what was asked outside the game. */
export function rowsOf(told: Learned): CheckRow[] {
  const against = `version ${told.sides.before.version}`;
  const usual = { detail: false, studied: 0, against, guessing: 0, caution: "", key: "" };
  return [
    { ...usual, id: "games", name: "New games won", general: false, asked: "games", decides: true, questions: told.games, before: told.sides.before, after: told.sides.after, gap: told.gap, meaning: told.meaning },
    ...told.outside.map((one): CheckRow => ({ ...usual, id: one.id, name: one.name, general: false, asked: "questions", decides: false, questions: one.questions, before: one.before, after: one.after, gap: one.gap, meaning: one.meaning })),
  ];
}

export function amountsOf(told: Learned): { name: string; sides: [string, string] }[] {
  const { before, after } = told.sides;
  return [
    { name: "Model calls per game, on average", sides: [before.calls.toFixed(1), after.calls.toFixed(1)] },
    ...told.depths.map((one) => ({ name: `Won with recipes ${one.depth} levels deep`, sides: [`${one.before} of ${one.games}`, `${one.after} of ${one.games}`] as [string, string] })),
  ];
}

const LATEST = 24;
/** The seconds left at the pace of the latest games, or null while it is too early to tell. */
export function leftOf(progress: { at: string; payload: Payloads["progress"] }[]): number | null {
  const [first, last] = [progress.slice(-LATEST)[0], progress.at(-1)];
  if (!first || !last) return null;
  const games = last.payload.done - first.payload.done;
  const seconds = (Date.parse(last.at) - Date.parse(first.at)) / 1000;
  return games < LATEST / 2 || seconds <= 0 ? null : ((last.payload.total - last.payload.done) * seconds) / games;
}

/** The step a finished run opens on: its comparison, or the sentence that stopped it before any training. */
export const endOf = (pipeline: Pipeline): Step | undefined => pipeline.steps.findLast((step) => step.status === "done");
export const stoppedEarly = (pipeline: Pipeline) => Boolean(pipeline.config.mistakes) && pipeline.status === "done" && pipeline.steps.some((step) => step.name === "train" && step.status === "skipped");
