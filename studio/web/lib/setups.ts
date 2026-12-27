import type { BenchmarkLine } from "./types";

/** The versions kept from the tests, on the messages of one data set: two sets are never in the same table. */
export const asideHref = (dataVersion: number | undefined) => `/benchmark/?view=versions&on=aside${dataVersion === undefined ? "" : `&data=${dataVersion}`}`;

/** The data set that holds the most versions that haven't seen the tests, and the newest of them when two hold as many. */
export function mostUntested(lines: BenchmarkLine[]): number | undefined {
  const held = new Map<number, number>();
  for (const line of lines) if (line.state === "scored aside" && line.data_version !== undefined) held.set(line.data_version, (held.get(line.data_version) ?? 0) + 1);
  return [...held].sort(([a, many], [b, more]) => more - many || b - a)[0]?.[0];
}

export const isPrompt = (line: BenchmarkLine) => line.kind !== "trained" && line.kind !== "reference";

/** The set-ups to read first, in the order of `lines`: every version, the highest score of the test whoever has it, the best prompt and the original
 * for the model of the title, the set-up picked, and the reference answers. A better prompt is never among the others. */
export function firstOf(lines: BenchmarkLine[], test: string, best: BenchmarkLine | undefined, picked: BenchmarkLine | undefined): BenchmarkLine[] {
  const highest = lines.find((line) => line.kind !== "reference" && line.tests[test]);
  return lines.filter((line) => !isPrompt(line) || line === highest || line === best || line === picked || (line.kind === "original" && line.model === best?.model));
}
