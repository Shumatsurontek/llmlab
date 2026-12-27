import { count, METHOD_NAMES, usd } from "./format";
import type { MethodId, SideBySide, SideRun, SideVerdict, Versus } from "./types";

const WORDS = ["No", "One", "Two", "Three"];
export const inWords = (value: number) => WORDS[value] ?? String(value);
export const inSmallWords = (value: number) => inWords(value).toLowerCase();
export const listed = (names: string[]) => (names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`);
export const methodOf = (run: { method: MethodId }) => METHOD_NAMES[run.method];
const namesOf = (runs: SideRun[]) => listed(runs.map(methodOf));

export const isOver = (run: SideRun) => run.status === "failed" || run.status === "stopped";
export const isAtWork = (run: SideRun) => run.status === "running" || run.status === "waiting";
export const waitsForPrice = (run: SideRun) => isAtWork(run) && run.at === "price";
export const priceIsReady = (run: SideRun) => run.status === "waiting" && run.at === "price";
export const isTrained = (run: SideRun) => !run.training && !isOver(run) && !waitsForPrice(run);

/** What the page says while they train, and once none of them does. */
export function headlineOf(runs: SideRun[]): string {
  const going = runs.filter((run) => run.training);
  const failed = runs.filter((run) => run.status === "failed");
  const stopped = runs.filter((run) => run.status === "stopped");
  const trained = runs.filter(isTrained);
  const asking = runs.filter(waitsForPrice);
  const asks = `${namesOf(asking)} ${asking.length > 1 ? "wait for their" : "waits for its"} new price`;
  if (going.length === 0) {
    if (asking.length > 0) return `${asks}.`;
    if (trained.length === runs.length) return `${runs.length === 2 ? "Both" : `All ${inSmallWords(runs.length)}`} are trained.`;
    if (trained.length > 0) return `${namesOf(trained)} ${trained.length > 1 ? "are" : "is"} trained.`;
    return failed.length === runs.length ? `${runs.length === 2 ? "Both" : `All ${inSmallWords(runs.length)}`} failed.` : "No version was trained.";
  }
  const others = `${going.length > 1 && trained.length === 0 ? `The other ${inSmallWords(going.length)}` : namesOf(going)} ${going.length > 1 ? "go" : "goes"} on.`;
  const ended = [failed.length > 0 && `${namesOf(failed)} failed`, stopped.length > 0 && `${namesOf(stopped)} ${stopped.length > 1 ? "are" : "is"} stopped`, asking.length > 0 && asks].filter(Boolean);
  if (ended.length > 0) return `${ended.join(", ")}. ${others}`;
  if (trained.length > 0) return `${namesOf(trained)} ${trained.length > 1 ? "have" : "has"} finished. ${others}`;
  if (runs.every((run) => run.step === 0)) return `${inWords(runs.length)} machines are starting.`;
  if (runs.every((run) => run.checks.length === 0)) return "Too early to tell.";
  return `${runs.length === 2 ? "Both" : `All ${inSmallWords(runs.length)}`} are learning.`;
}

const LONG_SECONDS = 90;
export const leftOf = (seconds: number) => (seconds > LONG_SECONDS ? `${Math.round(seconds / 60)} min` : `${Math.max(10, Math.ceil(seconds / 10) * 10)} s`);

/** The time that is left and the money, on one line. A version that is over can't spend any more. */
export function moneyOf(runs: SideRun[], simulated: boolean): string {
  const spent = runs.reduce((sum, run) => sum + run.usd, 0);
  const most = runs.reduce((sum, run) => sum + run.most_usd, 0);
  const going = runs.filter((run) => run.training);
  const paid = simulated ? " Simulated dollars." : "";
  if (going.length === 0) return `${usd(spent)} spent in all.${paid}`;
  const known = going.flatMap((run) => (run.seconds_left === null ? [] : [run.seconds_left]));
  const left = known.length > 0 ? `About ${leftOf(Math.max(...known))} left on Modal. ` : "The curves start with the first check. ";
  return `${left}${usd(spent)} so far, ${usd(most)} at most.${paid}`;
}

export function progressOf(run: SideRun): string {
  if (run.status === "failed" && (run.at === "train" || run.at === "price")) return run.step > 0 ? `Failed, step ${count(run.step)}` : "Failed at the start";
  if (run.status === "stopped" && (run.at === "train" || run.at === "price")) return run.step > 0 ? `Stopped, step ${count(run.step)}` : "Stopped at the start";
  if (waitsForPrice(run)) return "Waits for its new price";
  if (!run.training) return run.kept_step === null ? "Trained" : `Step ${count(run.kept_step)} kept`;
  return run.step > 0 ? `Step ${count(run.step)} of ${count(run.total)}` : run.phase || "Waiting for a machine";
}

/** Why some versions ended. A reason that several share is said once. */
export function reasonsOf(runs: SideRun[]): string[] {
  const reasons = [...new Set(runs.map((run) => run.error).filter(Boolean))];
  const ended = (reason: string) => runs.filter((run) => run.error === reason);
  return reasons.map((reason) => (ended(reason).length === runs.length ? reason : `${namesOf(ended(reason))}: ${reason}`));
}

/** The step of an answer. Before the first one, it is still the original that speaks. */
export const answeredAt = (run: SideRun, step: number) => (step === 0 ? "before training" : isOver(run) ? `step ${count(step)}` : "");

const HOME_WORK: Record<string, string> = { export: "Making its model file", score: "Starting its scores" };
/** Where the work on this Mac is, one version after the other. */
export function homeOf(run: SideRun, working: boolean): string {
  if (run.status === "failed") return run.at === "train" ? "Failed in training" : "Failed";
  if (run.status === "stopped") return "Stopped";
  if (run.status === "waiting") return "Waits for its new price";
  if (run.status === "done") return "Done";
  if (!working) return "Waiting for its turn";
  if (run.phase.startsWith("Paused")) return run.phase;
  return run.at === "score" && run.progress.total ? `${count(run.progress.done!)} of ${count(run.progress.total)} answers` : (HOME_WORK[run.at] ?? "Starting");
}

const whole = (share: number) => Math.round(Math.abs(share) * 100);
export const points = (share: number) => (whole(share) === 1 ? "1 point" : `${whole(share)} points`);

function between({ low, high }: Versus): string {
  if (low < 0 && high > 0) return `between ${points(low)} behind and ${points(high)} ahead`;
  const [near, far] = [whole(low), whole(high)].sort((a, b) => a - b);
  return near === 0 ? `up to ${points(far! / 100)}` : `between ${near} and ${far} points`;
}

const REASONS = { cheapest: "the cheapest", equal: "at the same score and price", sound: "with no sure loss elsewhere" };
const versionOf = (run: SideRun) => `version ${run.version}`;
const named = (run: SideRun) => `${versionOf(run)} (${methodOf(run)})`;
const upper = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** Players side by side. Only whole games choose, and the version that is kept plays them, so nothing is picked here. */
function beforeTheGames(group: SideBySide, verdict: SideVerdict): { title: string; text: string } {
  const find = (id: string | undefined) => group.runs.find((run) => run.id === id)!;
  const [best, rival] = [find(verdict.best), find(verdict.rival)];
  const lead = verdict.gaps[best.id]![rival.id]!;
  const gap = whole(lead.gain) === 0 ? `${upper(named(best))} and ${named(rival)} are level on the next call` : `${upper(named(best))} is ${points(lead.gain)} ahead of ${named(rival)} on the next call${lead.certain ? "" : ", which could be chance"}`;
  const losses = group.runs.flatMap((run) => (run.lost ? [`${upper(versionOf(run))}: ${run.lost.fell}`] : []));
  return { title: verdict.close ? "Too close to tell" : "These versions haven't played whole games yet", text: [`${gap}.`, ...losses, "Whole games decide, and the version that you keep plays them."].join(" ") };
}

/** The choice that the server made, in words. It never says that a method is better: each was trained once. */
export function verdictSaid(group: SideBySide, verdict: SideVerdict): { title: string; text: string } {
  const find = (id: string | null | undefined) => group.runs.find((run) => run.id === id)!;
  if (verdict.kind === "none") return { title: "No version is left to compare", text: `${usd(group.runs.reduce((sum, run) => sum + run.usd, 0))} was spent in all. Your examples are kept.` };
  const pick = find(verdict.pick);
  if (verdict.kind === "alone") return { title: `Only ${named(pick)} is left, so there is nothing to compare`, text: "Its score says nothing about the other methods. You can still use it as an ordinary version." };
  if (verdict.games_decide) return beforeTheGames(group, verdict);
  const [best, rival] = [find(verdict.best), find(verdict.rival)];
  const lead = verdict.gaps[best.id]![rival.id]!;
  if (verdict.kind === "close") {
    const gap = whole(lead.gain) === 0 ? `${upper(named(best))} and ${named(rival)} are level` : `${upper(named(best))} scored ${points(lead.gain)} higher than ${named(rival)}, which could be chance`;
    return { title: `Too close to tell. Keep ${versionOf(pick)}, ${verdict.reason === "higher" ? `the best score at the ${pick === best ? "same" : "lowest"} price` : REASONS[verdict.reason ?? "sound"]}`, text: `${gap}: the true gap is likely ${between(lead)}.` };
  }
  const ahead = `${points(lead.gain)} ahead of ${named(rival)}`;
  const range = `The true gap is likely ${between(lead)}.`;
  if (verdict.kind === "lost" && verdict.close) return { title: `Too close to tell, and ${versionOf(pick)} ${pick.lost?.said ?? "scored lower elsewhere"}`, text: `${pick.lost?.fell ?? ""} ${upper(named(best))} is ${ahead}, which could be chance. ${range}`.trim() };
  if (verdict.kind === "lost") return { title: `${upper(named(pick))} scores highest, but it ${pick.lost?.said ?? "scored lower elsewhere"}`, text: `${pick.lost?.fell ?? ""} On your messages, it is ${ahead}. ${range}`.trim() };
  return { title: `Keep ${versionOf(pick)}, trained with ${methodOf(pick)}`, text: `It is ${ahead}. ${range}` };
}

/** One gap in a cell of the table. */
export function gapSaid(versus: Versus): string {
  const said = whole(versus.gain) === 0 ? "Level" : `${points(versus.gain)} ${versus.gain < 0 ? "behind" : "ahead"}`;
  return versus.certain ? said : `${said}, or chance`;
}

/** How much luck adds to the best of several, on these messages. Under half a point it isn't worth a number. */
export function flatterySaid(verdict: SideVerdict, compared: number): string {
  const by = whole(verdict.flattery ?? 0);
  return `Picking the best of ${inSmallWords(compared)} flatters its score${by > 0 ? `, here by up to about ${points(by / 100)}` : ""}.`;
}

const DRAFTS = ["/start", "/goals", "/dataset", "/taken", "/traces"];
const SHARED = ["/saphira", "/agents", "/settings"];
const isUnder = (here: string, paths: string[]) => paths.some((path) => here.startsWith(path));

/** Pages that belong to no use case until the person has picked one. */
export const isShared = (here: string) => isUnder(here, SHARED);
/** An empty studio opens on the ways to begin, so its home belongs to no use case. */
export const isDrafting = (here: string, { empty, picked }: { empty: boolean; picked: boolean }) => isUnder(here, DRAFTS) || (empty && (here === "/" || (!picked && isShared(here))));
