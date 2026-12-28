import { count, lasts, lower } from "./format";
import type { BenchmarkLine, OtherPrompts, Verdict } from "./types";

/** The versions kept from the tests, on the messages of one data set: two sets are never in the same table. */
export const asideHref = (dataVersion: number | undefined) => `/benchmark/?view=versions&on=aside${dataVersion === undefined ? "" : `&data=${dataVersion}`}`;

/** The data set that holds the most versions that haven't seen the tests, and the newest of them when two hold as many. */
export function mostUntested(lines: BenchmarkLine[]): number | undefined {
  const held = new Map<number, number>();
  for (const line of lines) if (line.state === "scored aside" && line.data_version !== undefined) held.set(line.data_version, (held.get(line.data_version) ?? 0) + 1);
  return [...held].sort(([a, many], [b, more]) => more - many || b - a)[0]?.[0];
}

export const isPrompt = (line: BenchmarkLine) => line.kind !== "trained" && line.kind !== "reference";

/** The set-ups to read first, in the order of `lines`: the version of the title, those still being scored, the highest score of the test whoever has it, the best prompt and the original
 * for the model of the title, the set-up picked, and the reference answers. The highest score is never among the others. */
export function firstOf(lines: BenchmarkLine[], test: string, best: BenchmarkLine | undefined, picked: BenchmarkLine | undefined, lead = picked): BenchmarkLine[] {
  const highest = lines.find((line) => line.kind !== "reference" && line.tests[test]);
  return lines.filter((line) => line.kind === "reference" || (line.kind === "trained" && !line.tests[test]) || line === lead || line === highest || line === best || line === picked || (line.kind === "original" && line.model === best?.model));
}

export const isScoring = ({ status }: OtherPrompts) => status === "waiting" || status === "running";

/** Where the search of the best prompt is, and what it still takes. */
export function leftSaid({ status, stage, reason, way, left, ways, time: takes, messages, cannot }: OtherPrompts): string {
  const tried = `${ways - left.length} of ${ways} prompts tried on ${messages} messages kept aside`;
  const time = takes ? lasts(takes) : "";
  if (stage === "aside") {
    if (status === "running") return `${tried}. Now “${lower(way)}”, ${time} left in all.`;
    if (status === "waiting") return `${tried}. The rest waits for this Mac, ${time} in all. What you start goes first.`;
    return cannot || `${reason ? `${reason} ` : ""}${tried}. Only the best one then meets the test.`;
  }
  if (status === "running") return `The best prompt is chosen. “${way}” now meets the test, ${time} left.`;
  if (status === "waiting") return `The best prompt is chosen. The test waits for this Mac, ${time}. What you start goes first.`;
  return `${reason ? `${reason} ` : ""}The best prompt is chosen, and not scored on the test yet.`;
}

/** Whether a best prompt was chosen on the test itself, as the first results were, and can be chosen again. */
export const chosenOnTest = ({ status, chosen_on }: OtherPrompts) => status === "done" && chosen_on === "test";
export const CHOSEN_ON_TEST = "Best prompt chosen on the test.";

/** Said when a prompt scores higher on the test than the "best" one, which was settled earlier, on messages kept aside. */
export function chosenEarlier(best: number | undefined, others: number[], verdict: Pick<Verdict, "chosen_on" | "messages"> | undefined): string {
  if (best === undefined || verdict?.chosen_on !== "aside" || !others.some((score) => score > best)) return "";
  return `The best prompt was chosen before this test, on ${count(verdict.messages!)} messages kept aside, so another prompt can score higher here.`;
}
