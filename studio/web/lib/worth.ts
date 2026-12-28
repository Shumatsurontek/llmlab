import type { Benchmark, BenchmarkLine, Cut, Longer, PromptCheck } from "@/lib/types";
import { between, lasts, lower, roughly, sameClock, TIMED_APART, upper } from "./format";

type Result = NonNullable<PromptCheck["result"]>;
const whole = (share: number) => Math.round(share * 100);
const points = (value: number) => `${value} point${value === 1 ? "" : "s"}`;
const lasting = (seconds: number) => (seconds < SECONDS_UP_TO ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`);
const tokens = (value: number) => value.toLocaleString("en-US");
const LONGER = 1.5;
const WRITTEN_CHARACTERS = 100;
const SLOWER = 1.5;
const SECONDS_UP_TO = 300;

export const NOT_MEASURED = "Nobody knows yet what this model gets without training. A good prompt can be enough.";

/** What the original already does and what that leaves to win. It never promises what a training would do. */
export function alreadySaid({ lines, best, messages }: Result): string {
  const top = lines.find((line) => line.name === best)!;
  const left = 100 - whole(top.score);
  return `${best === "original" ? "The original with no prompt" : "The best prompt"} already gets ${whole(top.score)}% right (${whole(top.low)}% to ${whole(top.high)}%) on ${messages} messages kept aside. ${left === 0 ? "Nothing is left to win." : `About ${points(left)} ${left === 1 ? "is" : "are"} left to win.`}`;
}

/** The messages kept aside help to choose. The test judges the version, and it can miss a small gain. */
export function testSaid({ lines, best }: Result, test: PromptCheck["test"]): string {
  if (!test) return "";
  const top = lines.find((line) => line.name === best)!;
  const judges = `${test.name}, ${test.questions} other questions, judges the version.`;
  if (test.least_to_show === null) return `${judges} Even a perfect version might not show a real gain there.`;
  return `${judges} To show a real gain there, a version has to reach about ${whole(test.least_to_show)}%, ${points(whole(test.least_to_show) - whole(top.score))} more.`;
}

/** Whose answers the length limit stopped, among the set-ups that a text names. */
export const cutSaid = (named: { name: string; cut?: Cut }[]): string => named.flatMap(({ name, cut }) => (cut ? [`${name}: ${cut.said}.`] : [])).join(" ");

const joined = (names: (string | number)[]) => (names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : `${names[0]}`);

/** A forced format ends an answer by itself, and nothing else tells that the model was still writing. */
export function filledSaid(named: { label: string; filled?: number | null }[], questions: number): string {
  const held = named.filter((line) => line.filled);
  if (held.length === 0) return "";
  return `${joined(held.map((line) => `“${line.label}”`))} may score higher than shown: ${joined(held.map((line) => line.filled!))} of ${held.length > 1 ? "their" : "its"} ${questions} answers ran on to the end of the forced format.`;
}

const plainOf = ({ lines }: Result) => lines.filter((line) => line.name !== "thinking").sort((a, b) => b.score - a.score || (sameClock(a, b) ? a.seconds - b.seconds : 0))[0];

const PROMPTS = ["prompt", "grammar", "examples"];
/** The most that the studio gives to an answer. One that still doesn't end there isn't asked again. */
const LONGEST_ANSWER = 2048;

/** Prompts whose answers were cut can't be put in order: some of those answers would have been right. When almost nothing was cut for the version and the best prompt, their gap doesn't come from it. */
export function orderSaid(data: Benchmark, test: string, lead: BenchmarkLine | undefined, best: BenchmarkLine | undefined): string {
  const held = data.lines.filter((line) => PROMPTS.includes(line.kind) && line.model === lead?.model && line.tests[test]?.cut);
  if (!lead || held.length === 0) return "";
  const { questions } = data.tests.find((entry) => entry.id === test)!;
  const counts = held.map((line) => line.tests[test]!.cut!.count).toSorted((a, b) => b - a);
  const listed = counts.length > 1 ? `${counts.slice(0, -1).join(", ")} and ${counts.at(-1)}` : `${counts[0]}`;
  const first = held.length > 1 ? `${held.length} prompts without thinking may score higher than shown, so don't trust their order: ${listed} of their ${questions} answers were cut` : `“${held[0]!.label}” may score higher than shown: ${listed} of its ${questions} answers were cut`;
  const [mine, top] = [lead.tests[test]!, best?.tests[test]];
  if (data.answer_tokens >= LONGEST_ANSWER) return `${held.length > 1 ? `Without thinking, ${listed} of the ${questions} answers of ${held.length} prompts` : `${listed} of the ${questions} answers of “${held[0]!.label}”`} still didn't end at ${tokens(data.answer_tokens)} pieces of text. They count as wrong.`;
  const clear = top && !mine.cut && !top.cut ? ` The gap with the best prompt doesn't come from this: ${mine.stopped} and ${top.stopped} were cut there.` : "";
  return `${first} at ${data.answer_tokens.toLocaleString("en-US")} pieces of text and count as wrong.${clear}`;
}

const keptSaid = (gone: string[]) => (gone.length === 0 ? "" : ` ${gone.join(", ")} ${gone.length === 1 ? "keeps its score: its model file is" : "keep their scores: their model files are"} gone.`);

/** Before and during a new scoring of the cut answers. It promises more room, and no better score. */
export function longerSaid(longer: Exclude<Longer, { status: "done" }>): string {
  const { status, reason, phase, from, to, cut, aside, gone } = longer;
  if (status === "running") return `${phase || "Starting"}. The scores change together, at the end.`;
  if (status === "waiting") return "It waits for this Mac. What you start goes first, and no answer is lost.";
  const where = aside > 0 ? `${tokens(cut)} cut answers of the test and ${tokens(aside)} of the messages kept aside` : `${tokens(cut)} cut answers`;
  return `${reason ? `${reason} ` : ""}Asks the ${where} again, up to ${tokens(to)} pieces of text instead of ${tokens(from)}. Some may still not end. The finished ones stay.${keptSaid(gone)}`;
}

/** What the longer limit changed on one test. An answer that still doesn't end counts as wrong. */
export function lengthenedSaid(longer: Longer | null, test: string, model: string | undefined): string {
  if (longer?.status !== "done") return "";
  const own = longer.changes.filter((change) => change.test === test && change.model === model);
  if (!own.some((change) => change.cut_before > 0)) return "";
  const moved = own.filter(({ before, after }) => whole(before) !== whole(after));
  const still = own.reduce((sum, change) => sum + change.cut_after, 0);
  const scores = moved.map(({ label, before, after }) => `“${label}” from ${whole(before)}% to ${whole(after)}%`).join("; ");
  return `Cut answers were asked again, up to ${tokens(longer.to)} pieces of text instead of ${tokens(longer.from)}${scores ? `: ${scores}` : ", and no score moved"}. ${still === 0 ? "All of them now end." : `${still === 1 ? "1 still doesn't end: it counts as wrong, and isn't" : `${tokens(still)} still don't end: they count as wrong, and aren't`} asked again.`}${keptSaid(longer.gone)}`;
}

/** The cuts of the best prompt, and of the fastest one that a text compares it with. */
export function cutsOf(result: Result): string {
  const top = result.lines.find((line) => line.name === result.best)!;
  const plain = speedSaid(result) ? plainOf(result)! : top;
  return cutSaid([{ name: top.label, cut: top.cut }, ...(plain === top ? [] : [{ name: plain.label, cut: plain.cut }])]);
}

/** A fair reason to train when few points are left: the best prompt thinks first, and a trained model doesn't. */
export function speedSaid(result: Result): string {
  const { lines, best, messages } = result;
  const top = lines.find((line) => line.name === best)!;
  const plain = plainOf(result);
  if (best !== "thinking" || !plain || !sameClock(top, plain) || top.seconds < SLOWER * plain.seconds) return "";
  return `Speed can be a reason to train: this prompt thinks first and takes ${roughly(top)}${lasting(top.seconds)} for ${messages} answers, against ${roughly(plain)}${lasting(plain.seconds)} for the best one without thinking (${whole(plain.score)}%). The same score without thinking would be a gain.`;
}

export const leftSaid = (check: Pick<PromptCheck, "status" | "time_left">): string =>
  check.status === "waiting" ? "it waits for this Mac" : check.time_left === null ? "its time left shows after the first answers" : `${lasts(check.time_left)} left`;

/** Before the first measure. A wide range is honest: some models write a page before a one-line answer. */
export const timeSaid = (estimate: PromptCheck["estimate"], name: string): string =>
  estimate.measured ? `${upper(lasts(estimate))}, like the last one.` : `${upper(between(estimate))}: ${name} was never timed on these messages. The time gets exact while it runs.`;

/** The studio's own scores on a benchmark made from this dataset, before anyone pays to train on it. */
export function untrainedSaid(already: { benchmark: string; model: string; score: number; low: number; high: number }[]): string {
  const [first] = already;
  if (!first) return "";
  const said = already.map((one) => `${one.model} already gets ${whole(one.score)}% right (${whole(one.low)}% to ${whole(one.high)}%)`).join(", ");
  return `Without training, ${said} on ${first.benchmark}, the benchmark here that comes from this dataset.`;
}

/** Before another version: what the best one got on the test against the best prompt, then what could change it. Only measured facts, and what nobody measured is said as such. */
export function againSaid(data: Benchmark, model: string, dataVersion: number | undefined): string[] {
  const { main_test: test, main_metric: metric } = data;
  const own = data.lines.filter((line) => line.kind === "trained" && line.model === model && line.tests[test] && (line.verdicts[test] || line.so_far[test]));
  const lead = own.toSorted((a, b) => b.tests[test]!.metrics[metric]! - a.tests[test]!.metrics[metric]! || b.version! - a.version!)[0];
  if (!lead || data.game) return [];
  if (!lead.verdicts[test]) {
    const plain = data.lines.find((line) => line.kind === "prompt" && line.model === model)!.tests[test]!;
    return [`On the ${lower(data.tests.find((entry) => entry.id === test)!.name)}, version ${lead.version} gets ${whole(lead.tests[test]!.metrics[metric]!)}% right and the plain prompt ${whole(plain.metrics[metric]!)}%. The other prompts aren't all scored yet: one of them may already be enough.`, orderSaid(data, test, lead, undefined)].filter(Boolean);
  }
  const { best, fast, versus, least_to_show: least } = lead.verdicts[test]!;
  const promptOf = (kind: string) => data.lines.find((line) => line.kind === kind && line.model === model)!.tests[test]!;
  const [mine, top, plain] = [lead.tests[test]!, promptOf(best), promptOf(fast)];
  const { name, questions } = data.tests.find((entry) => entry.id === test)!;
  const label = `version ${lead.version}`;
  const ahead = versus.certain && versus.gain > 0;
  const longer = plain.length >= WRITTEN_CHARACTERS && plain.length >= LONGER * mine.length;
  const same = lead.data_version === dataVersion;
  return [
    `On the ${lower(name)}, ${own.length > 1 ? `your best version, ${label},` : label} gets ${whole(mine.metrics[metric]!)}% right and the best prompt ${whole(top.metrics[metric]!)}%, on the same ${questions} questions. ${versus.certain ? "That gap is real." : "That gap could be chance."}${ahead ? "" : least === null ? " Even a perfect version might not show a real gain there." : ` To show a real gain, a version has to ${least === 1 ? `get all ${questions} right` : `reach about ${whole(least)}%`}.`}`,
    !sameClock(mine, top) ? TIMED_APART : top.seconds >= SLOWER * mine.seconds ? `What training gave is speed: ${roughly(mine)}${lasting(mine.seconds)} for ${questions} answers, against ${roughly(top)}${lasting(top.seconds)}.` : "",
    cutSaid([{ name: `Version ${lead.version}`, cut: mine.cut }, { name: "The best prompt", cut: top.cut }]),
    versus.certain && !ahead ? "" : orderSaid(data, test, lead, data.lines.find((line) => line.kind === best && line.model === model)),
    ahead ? "" : `What could change the result: ${same ? "another part of the data, since this run has the same examples" : "the new examples"}${longer ? `, or examples with longer answers (${label} writes about ${aboutTen(mine.length)} characters, the best prompt without thinking ${aboutTen(plain.length)})` : ""}. Nobody measured that here yet.`,
    ahead ? "" : "If the best prompt is enough for you, it needs no training.",
  ].filter(Boolean);
}
const aboutTen = (length: number) => (Math.round(length / 10) * 10).toLocaleString("en-US");
