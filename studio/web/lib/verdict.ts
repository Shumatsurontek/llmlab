import { exact, lower, perAnswer } from "./format";
import type { BenchmarkLine, Lost, StepStatus, Verdict, Versus } from "./types";

type Side = { score: number; seconds: number };
export type Said = { title: string; text: string };

const whole = (share: number) => Math.round(Math.abs(share) * 100);
const points = (share: number) => (whole(share) === 1 ? "1 point" : `${whole(share)} points`);

/** A sentence about the scores of a version, with what it lost elsewhere. A gain is never told alone. */
export function withLoss(title: string, name: string, lost: Lost | null | undefined, ahead: boolean): string {
  if (!lost) return title;
  return `${title}${ahead ? ", but " : `, and ${lower(name)} `}${lost.said}`;
}

/** Where the true gap likely is, in words that stay right when the range holds zero. */
function range({ low, high }: Versus): string {
  if (low < 0 && high > 0) return `the true one is likely between ${points(low)} behind and ${points(high)} ahead`;
  const [near, far] = [whole(low), whole(high)].sort((a, b) => a - b);
  return near === 0 ? `the true one is likely up to ${points(far! / 100)}` : `the true one is likely between ${near} and ${far} points`;
}

function gap(versus: Versus): string {
  if (versus.certain) return `${range(versus).replace("the true one", "The true gap")}.`;
  const said = whole(versus.gain) === 0 ? "They are level" : `A gap of ${points(versus.gain)} could be chance`;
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

const FASTER = 1.5;
const TENS = 20;
/** "about 70 times faster", or nothing when both answer at much the same speed. */
function faster(mine: number, theirs: number): string {
  const ratio = theirs / mine;
  const times = ratio >= 1 ? ratio : 1 / ratio;
  if (times < FASTER) return "";
  const said = times >= TENS ? Math.round(times / 10) * 10 : times < 10 ? Number(times.toFixed(1)) : Math.round(times);
  return `about ${said} times ${ratio >= 1 ? "faster" : "slower"}`;
}

/** A version against the best prompt in one line, for the first page. */
export function shortGap(versus: Versus, lost: Lost | null | undefined, mine: number, theirs: number, prompt: string): string {
  const place = whole(versus.gain) === 0 ? `Level with ${prompt}` : `${points(versus.gain).replace(/^./, (first) => first.toUpperCase())} ${versus.gain < 0 ? "behind" : "ahead of"} ${prompt}, ${versus.certain ? "a real gap" : "which could be chance"}`;
  const speed = faster(mine, theirs);
  return `${lost ? `${lost.fell} ` : ""}${place}${speed && `, and ${speed}`}.`;
}

/** A trained version against the best prompt: the gap with its range, then the time. A gap that the test can't show is never called a gain or a loss. */
export function verdictOf(name: string, verdict: Verdict, lost: Lost | null | undefined, mine: Side, best: Side, questions: number, prompt: string): Said {
  const { versus } = verdict;
  const title = versus.certain
    ? `${name} is ${points(versus.gain)} ${versus.gain < 0 ? "behind" : "ahead of"} ${prompt}`
    : `${name} and ${prompt} are too close to call`;
  const [own, theirs] = [perAnswer(mine.seconds, questions), perAnswer(best.seconds, questions)];
  const ahead = versus.certain && versus.gain > 0;
  return { title: withLoss(title, name, lost, ahead), text: [...(lost ? [lost.fell, "On its own test,"] : []), `${exact(mine.score)} against ${exact(best.score)}.`, gap(versus), ...(own === theirs ? [] : [`It answers in ${own} instead of ${theirs}.`])].join(" ") };
}

/** The fair comparison at a similar speed: against the best prompt that does not think first. */
export function withoutThinking(name: string, verdict: Verdict, fast: Side, prompt: string): string {
  if (verdict.fast === verdict.best) return "";
  const fair = verdict.versus_fast;
  const side = whole(fair.gain) === 0 ? "level" : `${points(fair.gain)} ${fair.gain < 0 ? "behind" : "ahead"}`;
  return `Against ${prompt} without thinking (${exact(fast.score)}), ${lower(name)} is ${side}. ${gap(fair)}`;
}

export const scoreOf = (line: BenchmarkLine, test: string, metric: string) => line.tests[test]?.metrics[metric];
