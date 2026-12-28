import { exact, inPoints, lower, perAnswer, percent, sameClock, TIMED_APART } from "./format";
import type { Benchmark, BenchmarkLine, Lost, StepStatus, Verdict, Versus } from "./types";

type Side = { score: number; seconds: number; timed?: string; about?: boolean };
/** `text` stays under the title. `detail` is for the reader who asks how it is scored. */
export type Said = { title: string; text: string; detail: string };

const whole = (share: number) => Math.round(Math.abs(share) * 100);
const points = (share: number) => (inPoints(share) === "1" ? "1 point" : `${inPoints(share)} points`);
const level = (versus: Versus) => !versus.certain && whole(versus.gain) === 0;

/** A sentence about the scores of a version, with what it lost elsewhere. A gain is never told alone. */
export function withLoss(title: string, name: string, lost: Lost | null | undefined, ahead: boolean): string {
  if (!lost) return title;
  const joined = ahead ? ", but " : title.startsWith(`${name} is `) ? ", and " : `, and ${lower(name)} `;
  return `${title}${joined}${lost.said}`;
}

/** What each of these versions lost elsewhere, whatever its place on this test. */
export const lossesOf = (versions: { name: string; lost: Lost | null | undefined }[]) => versions.flatMap(({ name, lost }) => (lost ? [`${name}: ${lost.fell} `] : [])).join("");

/** Where the true gap likely is, in words that stay right when the range holds zero. */
function range({ low, high }: Versus): string {
  if (low < 0 && high > 0) return `the true one is likely between ${points(low)} behind and ${points(high)} ahead`;
  const [near, far] = [Math.abs(low), Math.abs(high)].sort((a, b) => a - b) as [number, number];
  return inPoints(near) === "0" ? `the true one is likely up to ${points(far)}` : `the true one is likely between ${inPoints(near)} and ${inPoints(far)} points`;
}

function gap(versus: Versus): string {
  if (versus.certain) return `${range(versus).replace("the true one", "The true gap")}.`;
  const said = level(versus) ? "They are level" : `A gap of ${points(versus.gain)} could be chance`;
  return `${said}: ${range(versus)}.`;
}

/** Any two set-ups on one test, in one sentence and its range. */
export function gapOf(name: string, other: string, versus: Versus): string {
  if (!versus.certain) return gap(versus);
  return `${name} is ${points(versus.gain)} ${versus.gain < 0 ? "behind" : "ahead of"} ${other}. ${gap(versus)}`;
}

/** A step without its result: at work, stopped before its end, or not reached yet. */
export function unfinished(status: StepStatus, name: string, phase: string | undefined): string {
  if (status === "stopped" || status === "failed") return `${name} is not finished`;
  return status === "running" ? (phase ?? `${name} is in progress`) : `${name} is next`;
}

/** What a reader needs before trusting a gap. The size a test usually detects never decides a verdict. */
export function helpOf(versus: Versus | undefined, versions: number): string {
  const rule = "A gap is real when its 95% range, read message by message, excludes zero.";
  const reach = versus && whole(versus.detectable) > 0 ? ` This many messages usually detect gaps of about ${points(versus.detectable)}.` : "";
  return `${rule}${reach}${versions > 1 ? ` You compare ${versions} versions: the more you compare, the more likely one wins by luck.` : ""}`;
}

/** A version against the best prompt in one line, for the first page. */
export function shortGap(versus: Versus, lost: Lost | null | undefined, prompt: string): string {
  const place = level(versus) ? `Level with ${prompt}` : `${points(versus.gain).replace(/^./, (first) => first.toUpperCase())} ${versus.gain < 0 ? "behind" : "ahead of"} ${prompt}, ${versus.certain ? "a real gap" : "which could be chance"}`;
  return `${lost ? `${lost.fell} ` : ""}${place}.`;
}

/** A trained version against the best prompt: the gap with its range, then the scores and the time. A gap that the test can't show is never called a gain or a loss. */
export function verdictOf(name: string, verdict: Verdict, lost: Lost | null | undefined, mine: Side, best: Side, questions: number, prompt: string): Said {
  const { versus } = verdict;
  const title = versus.certain
    ? `${name} is ${points(versus.gain)} ${versus.gain < 0 ? "behind" : "ahead of"} ${prompt}`
    : `${name} and ${prompt} are too close to call`;
  const [own, theirs] = [perAnswer(mine, questions), perAnswer(best, questions)];
  const ahead = versus.certain && versus.gain > 0;
  return { title: withLoss(title, name, lost, ahead), text: gap(versus), detail: [...(lost ? [lost.fell, "On its own test,"] : []), `${exact(mine.score)} against ${exact(best.score)}.`, ...(!sameClock(mine, best) ? [TIMED_APART] : own === theirs ? [] : [`It answers in ${own} instead of ${theirs}.`])].join(" ") };
}

/** The fair comparison at a similar speed: against the best prompt that does not think first. */
export function withoutThinking(name: string, verdict: Verdict, fast: Side, prompt: string): string {
  if (verdict.fast === verdict.best) return "";
  const fair = verdict.versus_fast;
  const side = level(fair) ? "level" : `${points(fair.gain)} ${fair.gain < 0 ? "behind" : "ahead"}`;
  return `Against ${prompt} without thinking (${exact(fast.score)}), ${lower(name)} is ${side}. ${gap(fair)}`;
}

/** The score that stands for a version, and its words: whole games for a player, the main test for the others. */
export function standing(data: Pick<Benchmark, "game" | "main_test" | "main_metric">, line: BenchmarkLine | undefined): { score: number; said: string } | undefined {
  if (!line) return undefined;
  if (data.game) return line.games?.played ? { score: line.games.score, said: `${line.games.won} of ${line.games.of}` } : undefined;
  const score = scoreOf(line, data.main_test, data.main_metric);
  return score === undefined ? undefined : { score, said: percent(score) };
}
/** What `standing` measures, for a title or a column. */
export const standingName = (data: Pick<Benchmark, "game" | "main_test" | "tests">) => (data.game ? "Games won" : data.tests.find((entry) => entry.id === data.main_test)!.name);

export const scoreOf = (line: BenchmarkLine, test: string, metric: string) => line.tests[test]?.metrics[metric];

/** Before another version: what the last one and the best prompt got on the main test, in one line, then the gap with its range. */
export function soFar(data: Benchmark, model: string, prompt: string): { closed: string; open: string } | null {
  const { main_test: test, main_metric: metric } = data;
  const last = data.lines.filter((line) => line.kind === "trained" && line.model === model && (data.game ? line.games?.played : line.verdicts[test])).sort((a, b) => b.version! - a.version!)[0];
  if (!last) return null;
  if (data.game) return { closed: last.games!.said, open: "Whole games compare the versions of this use case." };
  const { best, versus, less_right } = last.verdicts[test]!;
  const top = data.lines.find((line) => line.kind === best && line.model === model)!;
  const { name, questions } = data.tests.find((entry) => entry.id === test)!;
  const share = (line: BenchmarkLine) => percent(line.tests[test]!.metrics[metric]!);
  return {
    closed: `${prompt.replace(/^t/, "T")} gets ${share(top)}, ${lower(last.label)} gets ${share(last)}${versus.certain ? "" : ", too close to call"}`,
    open: [`On the ${lower(name)}, ${questions} questions.`, gapOf(last.label, prompt, versus), less_right].filter(Boolean).join(" "),
  };
}
