import type { Architecture, MethodId } from "./types";

export type Trains = { method: MethodId; rank: number };
type Named = { name: string; architecture: Architecture };
type Part = Architecture["parts"]["attention"];

const [SAME_SIZE, NEARLY_TWICE] = [1.05, 1.95];
const isWhole = ({ method }: Trains) => method === "full";
export const trainedIn = (part: Part, how: Trains) => (isWhole(how) ? part.parameters : how.rank * part.lora + (how.method === "dora" ? part.dora : 0));
export const trainedOf = ({ parts }: Architecture, how: Trains) => Object.values(parts).reduce((sum, part) => sum + trainedIn(part, how), 0);
export const withAttention = ({ kinds }: Architecture) => kinds.filter((kind) => kind !== "conv").length;

/** One block of the line, with what is trained in each of its two parts. */
export function blockOf({ kinds, parts }: Architecture, index: number, how: Trains) {
  const kind = kinds[index]!;
  const share = (part: Part, copies: number) => ({ numbers: part.parameters / copies, trained: trainedIn(part, how) / copies });
  const alike = kinds.filter((one) => (one === "conv") === (kind === "conv")).length;
  return { kind, look: share(kind === "conv" ? parts.convolution : parts.attention, alike), feed: share(parts.feed_forward, kinds.length) };
}

export const numbers = (value: number) => (value >= 1e9 ? `${(value / 1e9).toFixed(2)} billion` : `${(value / 1e6).toFixed(value < 1e7 ? 1 : 0)} million`);

/** DoRA leaves out the layers that have rows of zeros, and only the weights tell which. */
export const roughly = ({ method }: Trains) => (method === "dora" ? "about " : "");
export function shareTrained(model: Architecture, how: Trains): string {
  if (isWhole(how)) return "all of it";
  const share = trainedOf(model, how) / model.parameters;
  return `an add-on of ${roughly(how)}${(share * 100).toFixed(share < 0.1 ? 1 : 0)}%`;
}

/** What is true of one model, or of any pair: how the sizes compare, then what differs in the blocks. It never says which is better. */
export function saidOf(one: Named, other?: Named): [string, string] {
  const [total, looks] = [one.architecture.kinds.length, withAttention(one.architecture)];
  if (!other) {
    const line = looks === total ? "Each uses attention: every piece of text can look at all the ones before it." : `${looks} use attention, to look far back. The other ${total - looks} only look at the last few pieces of text, which costs less.`;
    return [`${total} blocks, one after the other`, line];
  }
  const [big, small] = one.architecture.parameters >= other.architecture.parameters ? [one, other] : [other, one];
  const times = big.architecture.parameters / small.architecture.parameters;
  const bigger = times < NEARLY_TWICE ? `${Math.round((times - 1) * 100)}% bigger` : `${times.toFixed(1)} times bigger`;
  const same = looks / total === withAttention(other.architecture) / other.architecture.kinds.length;
  const uses = ({ name, architecture }: Named) => {
    const [own, all] = [withAttention(architecture), architecture.kinds.length];
    return `${name} uses attention in ${own === all ? `all ${all}` : `${own} of ${all}`} blocks.`;
  };
  return [`${times < SAME_SIZE ? "The same size" : `${big.name} is ${bigger}`}, built ${same ? "the same way" : "differently"}`, `${uses(one)} ${uses(other)}`];
}
