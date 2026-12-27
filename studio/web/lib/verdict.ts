import { exact, inPoints, lower, perAnswer } from "./format";
import type { BenchmarkLine, Lost, StepStatus, Verdict, Versus } from "./types";

type Side = { score: number; seconds: number };
/** `text` stays under the title. `detail` is for the reader who asks how it is scored. */
export type Said = { title: string; text: string; detail: string };

const whole = (share: number) => Math.round(Math.abs(share) * 100);
const points = (share: number) => (inPoints(share) === "1" ? "1 point" : `${inPoints(share)} points`);
const level = (versus: Versus) => !versus.certain && whole(versus.gain) === 0;

/** A sentence about the scores of a version, with what it lost elsewhere. A gain is never told alone. */
export function withLoss(title: string, name: string, lost: Lost | null | undefined, ahead: boolean): string {
  if (!lost) return title;
  return `${title}${ahead ? ", but " : `, and ${lower(name)} `}${lost.said}`;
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
  const [own, theirs] = [perAnswer(mine.seconds, questions), perAnswer(best.seconds, questions)];
  const ahead = versus.certain && versus.gain > 0;
  return { title: withLoss(title, name, lost, ahead), text: gap(versus), detail: [...(lost ? [lost.fell, "On its own test,"] : []), `${exact(mine.score)} against ${exact(best.score)}.`, ...(own === theirs ? [] : [`It answers in ${own} instead of ${theirs}.`])].join(" ") };
}

/** The fair comparison at a similar speed: against the best prompt that does not think first. */
export function withoutThinking(name: string, verdict: Verdict, fast: Side, prompt: string): string {
  if (verdict.fast === verdict.best) return "";
  const fair = verdict.versus_fast;
  const side = level(fair) ? "level" : `${points(fair.gain)} ${fair.gain < 0 ? "behind" : "ahead"}`;
  return `Against ${prompt} without thinking (${exact(fast.score)}), ${lower(name)} is ${side}. ${gap(fair)}`;
}

export const scoreOf = (line: BenchmarkLine, test: string, metric: string) => line.tests[test]?.metrics[metric];
