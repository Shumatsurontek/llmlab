import { count, percent } from "./format";
import { looksBack } from "./inside";
import type { BlockKind, InsideBlocks } from "./types";

export type Grid = number[][];
export type Token = { text: string; bytes: string; part: "message" | "mark" | "answer"; special: boolean };
export type Written = { tokens: Token[]; text: string; finished: boolean; added: Grid };
export type Model = "original" | "trained";
export type ViewName = "difference" | "control" | "before" | "after";
export type Activations = {
  id: string; question: string; before_tokens: number; tokens: Token[]; loop: Record<Model, Written>; seconds: number;
  sums: Partial<Record<"message" | "start" | "answer", { difference: number; control: number }>>; peaks: boolean;
  /** For each block and piece, the numbers that changed most: place, before, after. */
  moved: [place: number, before: number, after: number][][][];
} & Record<ViewName, Grid>;
type Estimate = { seconds: number; memory_gb: number; measured: boolean };
export type ActivationsOf = {
  version: number; model: string; status: "none" | "waiting" | "running" | "stopped" | "done"; reason: string; asked: string[]; cannot: string;
  estimates: { typed: Estimate; suggested: Estimate }; blocks: InsideBlocks | null; width: number | null;
  cost: { seconds: number; memory_gb: number; messages: number } | null;
  messages: { id: string; question: string; typed: boolean; seconds: number; measured_at: string; pieces: number }[];
  suggested: string[]; most_chars: number; typed_kept: number;
};

export const DRAWS = 3;
/** The server's word for a stop asked on this page: nothing to explain. */
export const OWN_STOP = "You stopped it.";
/** Each scale is fixed, so that two messages or two versions compare. Its marks are the squares of the key. */
export const VIEWS: Record<ViewName, { name: string; says: (version: number) => string; top: number; marks: number[] }> = {
  difference: { name: "Difference", says: () => "How much the two models differ, reading the same text", top: 1, marks: [0.05, 0.5, 1] },
  control: { name: "Random change", says: () => "The same gap, if the weights had moved as much at random", top: 1, marks: [0.05, 0.5, 1] },
  before: { name: "Before", says: () => "How far each block moves the text, in the original", top: 1.5, marks: [0.1, 0.75, 1.5] },
  after: { name: "After", says: (version) => `How far each block moves the text, in version ${version}`, top: 1.5, marks: [0.1, 0.75, 1.5] },
};

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
export const columnOf = (grid: Grid, column: number) => mean(grid.map((row) => row[column]!));
export const reachOf = (kind: BlockKind, blocks: InsideBlocks) => { const reach = looksBack(kind, blocks); return reach === null ? "everything" : `${reach} pieces`; };

const letters = new Intl.Segmenter("en", { granularity: "grapheme" });
const PICTURE = /\p{Extended_Pictographic}|\p{Regional_Indicator}|\u20E3/u;
export const isPicture = (text: string) => PICTURE.test(text);
/** The text in runs of words and single pictures. */
export function runsOf(text: string): { text: string; picture: boolean }[] {
  const found: { text: string; picture: boolean }[] = [];
  for (const { segment } of letters.segment(text)) {
    const picture = isPicture(segment);
    const last = found.at(-1);
    if (last && !picture && !last.picture) last.text += segment;
    else found.push({ text: segment, picture });
  }
  return found;
}

/** Pieces that only make sense together. `whole` is false when the answer was cut inside a character. */
export type Unit = { text: string; from: number; to: number; whole: boolean };
export function unitsOf(tokens: Token[]): Unit[] {
  const found: Unit[] = [];
  const decode = (bytes: number[]) => new TextDecoder().decode(new Uint8Array(bytes));
  const group = (from: number, to: number) => {
    const bytes = tokens.slice(from, to).map((token) => token.bytes.split(" ").map((hex) => parseInt(hex, 16)));
    const ends = new Set<number>();
    let at = 0;
    for (const { segment } of letters.segment(decode(bytes.flat()))) ends.add((at += new TextEncoder().encode(segment).length));
    let [first, length, open] = [from, 0, [] as number[]];
    bytes.forEach((piece, index) => {
      open.push(...piece);
      length += piece.length;
      if (!ends.has(length)) return;
      found.push({ text: decode(open), from: first, to: from + index + 1, whole: true });
      [first, open] = [from + index + 1, []];
    });
    if (first < to) found.push({ text: "", from: first, to, whole: false });
  };
  let from = 0;
  tokens.forEach((token, index) => {
    if (!token.special) return;
    if (from < index) group(from, index);
    if (index < tokens.length - 1) found.push({ text: token.text, from: index, to: index + 1, whole: true });
    from = index + 1;
  });
  if (from < tokens.length) group(from, tokens.length);
  return found;
}
/** The unit that the piece number `place`, counted from 1, belongs to. */
export const unitAt = (units: Unit[], place: number) => units.find((unit) => place > unit.from && place <= unit.to);

/** One message with what the page needs to draw it. `start` is the piece where the answer is chosen, `last` the last one read. */
export type Drawn = Activations & { start: number; last: number; steps: number; units: Record<Model, Unit[]> };
export function drawnFrom(found: Activations): Drawn {
  const start = found.tokens.findLastIndex((token) => token.part !== "answer");
  const last = found.tokens.at(-1)!.part === "answer" && found.tokens.at(-1)!.special ? found.tokens.length - 2 : found.tokens.length - 1;
  const steps = Math.max(found.loop.original.tokens.length, found.loop.trained.tokens.length);
  return { ...found, start, last, steps, units: { original: unitsOf(found.loop.original.tokens), trained: unitsOf(found.loop.trained.tokens) } };
}

export function headlineOf(message: Drawn, version: number): { title: string; proof: string } {
  const [own, read] = [message.sums.start!.difference, message.sums.message!.difference];
  return {
    title: message.peaks ? "The change peaks just before it answers" : `Where version ${version} differs from the original`,
    proof: `Reading the same text, the two models differ by ${percent(own)} just before the answer, against ${percent(read)} over the message. The instruction isn't counted.`,
  };
}

export const limitsOf = (message: Drawn, version: number): string[] => [
  "A big difference isn't proof that a block matters. Differences pile up from block to block, so the last blocks usually look the most changed.",
  `In the grid, both models read the same text: the message, then the answer of version ${version}. In the loop, each writes its own answer, so after the first piece they no longer read the same thing.`,
  `The same ${message.difference.length} blocks run again for each piece. What they worked out for the earlier pieces is kept.`,
  `"Random change" is what happens when the same weights move by the same amount in random directions, on average over ${DRAWS} draws. The figure under it is for the column shown.`,
  `The ${count(message.before_tokens)} pieces before the message, with the instruction, are read but not drawn.`,
  "\"Before\" and \"After\" show how far each block moves what it's given: 70% means by 70% of its size. The bars of the loop show the same thing, while each model writes. They look alike because training changes that little. It mostly changes where the text ends up, which is the difference.",
  "This is one message. The movable line in Blocks uses many more.",
];
