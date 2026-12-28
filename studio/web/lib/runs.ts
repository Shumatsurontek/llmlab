import { percent } from "./format";
import { listed } from "./side";
import type { Benchmark, BenchmarkLine, MethodId, PipelineStatus, PipelineSummary } from "./types";
import { standing } from "./verdict";

const isOpen = (run: PipelineSummary) => run.status === "running" || run.status === "waiting";
/** The versions trained side by side with this one, itself included. */
export const besideOf = (runs: PipelineSummary[], run: PipelineSummary) => (run.group === null ? [run] : runs.filter((other) => other.group === run.group));

/** Every version is scored and none is kept: the person has to choose. With one left there is nothing to choose. */
export const waitsForChoice = (beside: PipelineSummary[]) => beside.length > 1 && !beside.some(isOpen) && beside.every((run) => run.score === null) && beside.filter((run) => run.status === "done").length > 1;

/** The run that speaks for a comparison: the one at work, then the one kept, then one that ended well. */
export const speakerOf = (beside: PipelineSummary[]): PipelineSummary =>
  beside.find((run) => run.status === "waiting") ?? beside.find((run) => run.status === "running") ?? beside.find((run) => run.score !== null) ?? beside.find((run) => run.status === "done") ?? beside[0]!;

/** What comes first in the studio: a run in progress, or else the last one. */
export const firstRun = (runs: PipelineSummary[]): PipelineSummary | undefined =>
  runs.find((run) => run.status === "waiting") ?? runs.find((run) => run.status === "running") ?? (runs[0] && speakerOf(besideOf(runs, runs[0])));

export const namesOf = (versions: number[]) => (versions.length > 1 ? `Versions ${listed(versions.map(String))}` : `Version ${versions[0]}`);

type State = PipelineStatus | "choose";
export type RunRow = {
  id: string; runs: PipelineSummary[]; name: string; versions: number[]; note: string; methods: MethodId[]; score: number | null;
  /** The version whose score is shown, when the row holds several. */
  scored: number | null;
  /** The score as the page writes it: a share, or the games won. */
  said: string;
  state: State; made: BenchmarkLine | undefined; live: { run: PipelineSummary; version: number } | undefined;
};

/** One row for each run, and one for each comparison: it was approved once, and it opens one page. What is open comes first. */
export function rowsOf(runs: PipelineSummary[], data: Benchmark | null, numberOf: (run: PipelineSummary) => number): RunRow[] {
  const first = runs.filter((run, index) => run.group === null || runs.findIndex((other) => other.group === run.group) === index);
  const rows = first.map((run): RunRow => {
    const beside = besideOf(runs, run);
    const speaker = speakerOf(beside);
    const lines = (data?.lines ?? []).filter((line) => line.kind === "trained" && beside.some((one) => one.id === line.pipeline_id));
    const coming = beside.flatMap((one) => (isOpen(one) ? [numberOf(one)] : one.version === null ? [] : [one.version]));
    const versions = [...new Set([...lines.map((line) => line.version!), ...coming])].sort((a, b) => a - b);
    const newest = lines.toSorted((a, b) => b.version! - a.version!);
    const scoreOf = (line: BenchmarkLine) => standing(data!, line)?.score;
    const played = data?.game ? newest.filter((line) => scoreOf(line) !== undefined).toSorted((a, b) => scoreOf(b)! - scoreOf(a)!)[0] : undefined;
    const score = data?.game ? (played ? scoreOf(played)! : null) : speaker.score;
    const made = newest.find((line) => score !== null && scoreOf(line) === score) ?? newest.find((line) => line.pipeline_id === speaker.id) ?? newest[0];
    const training = beside.find((one) => one.at === "train" && one.status === "running");
    const failed = beside.filter((one) => one.status === "failed").length;
    const kept = beside.length > 1 && score !== null && made ? `version ${made.version} kept` : "";
    return {
      id: speaker.id, runs: beside, versions, name: versions.length > 0 ? namesOf(versions) : "No version", score,
      note: beside.length > 1 ? [kept, failed > 0 && failed < beside.length ? `${failed} failed` : ""].filter(Boolean).join(", ") : "",
      said: score === null ? "" : played ? standing(data!, played)!.said : percent(score),
      methods: [...new Set(beside.toSorted((a, b) => (a.version ?? 0) - (b.version ?? 0)).map((one) => one.method))],
      scored: versions.length > 1 && score !== null && made ? made.version! : null,
      state: waitsForChoice(beside) ? "choose" : speaker.status, made, live: training && { run: training, version: numberOf(training) },
    };
  });
  const place = (row: RunRow) => Number(!row.runs.some(isOpen));
  return rows.toSorted((a, b) => place(a) - place(b));
}
