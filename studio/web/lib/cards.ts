import type { Estimate, Machine, MethodId } from "./types";

export type Guess = Pick<Estimate, "expected_seconds" | "expected_usd" | "worst_usd">;

/** The cheapest card that nobody tried and that could do what the others can't. A person takes it, never the studio. */
export const cheapest = <T extends Pick<Guess, "expected_usd">>(cards: T[]): T | undefined => [...cards].sort((one, other) => one.expected_usd - other.expected_usd)[0];

/** Every version of a run trains on the same card, so it must be able to do all of them. */
export function untriedFor(guesses: Estimate[], methods: MethodId[], tried: (gpu: string) => boolean): (Guess & { gpu: Machine }) | undefined {
  const cards = [...new Set(guesses.map((one) => one.gpu))].filter((gpu) => gpu !== "mac" && !tried(gpu));
  const sums = cards.map((gpu) => ({ gpu, each: methods.map((method) => guesses.find((one) => one.gpu === gpu && one.method === method)!) }));
  return cheapest(sums.filter(({ each }) => each.every((one) => one.fits && !one.lacks_memory)).map(({ gpu, each }) => ({
    gpu, expected_usd: each.reduce((all, one) => all + one.expected_usd, 0), worst_usd: each.reduce((all, one) => all + one.worst_usd, 0), expected_seconds: Math.max(...each.map((one) => one.expected_seconds)),
  })));
}
