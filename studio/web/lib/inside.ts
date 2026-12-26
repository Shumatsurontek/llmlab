import { count, lower, percent, upper } from "./format";
import type { BlockKind, Inside, InsideBlocks, InsideGroup, InsidePlace, InsideScore, Side } from "./types";

type Measured = Inside & { lines: NonNullable<Inside["lines"]>; moved: NonNullable<Inside["moved"]>; looks: NonNullable<Inside["looks"]>; blocks: InsideBlocks };
export const isMeasured = (found: Inside): found is Measured => found.status === "done" && found.lines !== null && found.moved !== null && found.looks !== null && found.blocks !== null;
export type { Measured };

export const rateOf = ([right, of]: InsideScore) => right / of;
export const countOf = ([right, of]: InsideScore) => `${right} of ${of}`;
export const rangeOf = ([, , low, high]: InsideScore) => `${Math.round(low * 100)} to ${percent(high)}`;
export const ranged = (score: InsideScore) => `${countOf(score)} (${rangeOf(score)})`;
/** Two ranges that don't meet: strict, because every place of the line is looked at. */
export const below = (one: InsideScore, other: InsideScore) => one[3] < other[2];

/** Where the line stands: how many blocks are at its left. */
export const placeOf = (side: Side, blocks: number, total: number) => (side === "first" ? blocks : total - blocks);
export const ends = (found: Measured): [InsidePlace, InsidePlace] => [found.lines.first[0]!, found.lines.first.at(-1)!];
export const looksIn = (group: InsideGroup, place: Pick<InsidePlace, "scores">) => group.looks.filter((look) => look.name in place.scores);
export const groupsOf = (found: Measured) => found.looks.groups.filter((group) => looksIn(group, ends(found)[0]).length > 0);

/** When no question of these messages has an answer that code can find, only the form can be compared. */
function formOnly(found: Measured): { title: string; proof: Proof | null } {
  const [before, after] = ends(found);
  const look = groupsOf(found).flatMap((group) => looksIn(group, after)).find((entry) => !entry.knows);
  if (!look) return { title: "No clear change in its answers", proof: null };
  const [own, now] = [before.scores[look.name]!, after.scores[look.name]!];
  return {
    title: found.moved[look.name] === 1 ? "It now answers as agreed more often" : found.moved[look.name] === -1 ? "It answers as agreed less often" : "No clear change in its answers",
    proof: { lead: `${look.title}: `, before: ` ${ranged(own)}, `, after: ` ${ranged(now)}.`, rest: " Nothing here says whether its answers are right." },
  };
}

export type Proof = { lead: string; before: string; after: string; rest: string };
/** The headline and its proof, both written from the scores of the original and of the whole version. */
export function resultOf(found: Measured): { title: string; proof: Proof | null } {
  const { known, agreed, things, no_sign, written } = found.looks;
  const [before, after] = ends(found);
  const rose = (name: string) => found.moved[name] === 1;
  const [own, now] = [before.scores[known], after.scores[known]];
  const form = agreed.some(rose);
  const more = rose(known);
  const fewer = found.moved[known] === -1;
  const main = agreed[0]!;
  const apart = main in after.scores && rateOf(after.scores[main]!) < 0.5;
  const title = form ? (more ? `It now answers as agreed, with more ${things}` : fewer ? `It now answers as agreed, with fewer ${things}` : "Training mostly taught it how to answer")
    : more ? `It finds more ${things}${apart ? ", but doesn't answer as agreed" : ""}` : fewer ? `It finds fewer ${things} than the original` : "No clear change in its answers";
  if (!own || !now) return formOnly(found);
  return {
    title,
    proof: {
      lead: more ? `${upper(things)}, however they're written: ` : fewer ? `Fewer ${things}, however they're written: ` : `${no_sign}: `,
      before: ` finds ${ranged(own)}, `, after: ` finds ${ranged(now)}.`,
      rest: main in before.scores ? ` ${written}: ${ranged(before.scores[main]!)}, then ${ranged(after.scores[main]!)}.` : "",
    },
  };
}

/** Whether a mix does clearly worse than both the original and the whole version. */
export const worseThanBoth = (found: Measured, group: InsideGroup, place: InsidePlace) =>
  looksIn(group, place).some(({ name }) => ends(found).every((end) => below(place.scores[name]!, end.scores[name]!)));

const spread = (questions: number) => Math.round(((1.96 * Math.sqrt(0.5 / questions)) * 100) / 5) * 5;
const listed = (parts: string[]) => (parts.length < 2 ? parts.join("") : `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}`);

/** What the page shows and what it can't show, true for these scores only. */
export function limitsOf(found: Measured): string[] {
  const name = `Version ${found.version}`;
  const [before, after] = ends(found);
  const { known, generous } = found.looks;
  const { study } = found;
  const counted = groupsOf(found).filter((group) => group.questions && after.scores[group.looks[0]!.name]![1] < found.messages);
  const asked = after.scores[known]?.[1] ?? found.messages;
  const alone = study?.alone;
  return [
    `${name} was trained as a whole. Each point keeps that training in some blocks and puts the original back in the others. That isn't the same as training only those blocks, so it can't tell you which blocks to train.${alone ? ` With seed ${alone.seed}, the last ${alone.blocks} blocks give ${ranged(alone.kept)} right answers written as agreed when a full training is kept there, and ${ranged(alone.only)} when only they are trained. That is one training of each kind.` : ""}`,
    "A mix can do worse than both models, because its parts were never trained together. So the line doesn't show where the model keeps what it knows.",
    `It doesn't say where a skill was learned.${study?.single_block ? " Put any single block back to the original, and almost nothing changes." : ""}`,
    `Every point is a real run of the model on ${found.messages === found.of_messages ? "" : `the first ${count(found.messages)} of `}${count(found.of_messages)} messages. Nothing is guessed between two points.`,
    `${counted.length > 0 ? `There are only ${listed(counted.map((group) => `${after.scores[group.looks[0]!.name]![1]} ${group.questions}`))}. ` : ""}The shaded band is where the true score likely is. On ${count(asked)} messages, a gap under about ${spread(asked)} points can be chance, or a smaller one when a score is near 0 or 100%.`,
    `"However it's written" is generous: ${generous}.`,
    ...groupsOf(found).filter((group) => group.silent && rateOf(before.scores[group.looks[0]!.name]!) < 0.5).map((group) => `The original ${lower(group.looks[0]!.title)} alone on ${countOf(before.scores[group.looks[0]!.name]!)} questions. ${group.silent}`),
    ...(found.twins.length > 0 ? ["The trainings with other seeds use the same examples and settings. Trust what the curves share, not a detail of one."] : []),
    "These messages were kept aside from training, but they chose the step this version keeps. They aren't the test.",
    `All of this is with the instruction.${study?.without_instruction ? " Without it, the trained model no longer answers as agreed." : ""}`,
  ];
}

export const SHOWN_TOKENS = 400;
export const KIND_NAMES: Record<BlockKind, string> = { conv: "Short convolution", sliding_attention: "Local attention", full_attention: "Global attention" };
/** How much of a block its mark covers, by how far back it looks. */
export const REACH: Record<BlockKind, number> = { conv: 0.16, sliding_attention: 0.5, full_attention: 1 };
export const looksBack = (kind: BlockKind, blocks: InsideBlocks): number | null => (kind === "conv" ? blocks.conv! - 1 : kind === "sliding_attention" ? blocks.window : null);
export function kindsIn(blocks: InsideBlocks): [BlockKind, number][] {
  const counts = new Map<BlockKind, number>();
  blocks.kinds.forEach((kind) => counts.set(kind, (counts.get(kind) ?? 0) + 1));
  return [...counts].sort(([a], [b]) => REACH[a] - REACH[b]);
}

export type Written = { text: string; from: number; to: number };
const letters = new Intl.Segmenter("en", { granularity: "grapheme" });
/** The tokens of an answer, grouped where a whole character ends: half an emoji has no text of its own. */
export function writtenIn(pieces: string[]): Written[] {
  const bytes = pieces.map((piece) => piece.split(" ").map((hex) => parseInt(hex, 16)));
  const all = new TextDecoder().decode(new Uint8Array(bytes.flat()));
  const stops = new Set<number>();
  let at = 0;
  for (const { segment } of letters.segment(all)) stops.add((at += new TextEncoder().encode(segment).length));
  const found: Written[] = [];
  let [from, start, length] = [0, 0, 0];
  const whole = new Uint8Array(bytes.flat());
  bytes.forEach((piece, index) => {
    length += piece.length;
    if (!stops.has(length)) return;
    found.push({ text: new TextDecoder().decode(whole.slice(start, length)), from, to: index + 1 });
    [from, start] = [index + 1, length];
  });
  return found;
}
