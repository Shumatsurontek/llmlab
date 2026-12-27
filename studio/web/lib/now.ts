import { modelName } from "./format";
import { besideOf, namesOf, waitsForChoice } from "./runs";
import { inWords } from "./side";
import type { Benchmark, PipelineSummary, StepName, Studio } from "./types";

export type Now = { title: string; text: string; action: { label: string; href: string } };

/** The number of the version that a run is making, or has just made. */
export function versionOf(data: Benchmark | null, run: Pick<PipelineSummary, "id" | "loop"> & Partial<Pick<PipelineSummary, "version">>): number {
  if (run.version) return run.version;
  const lines = data?.lines ?? [];
  return lines.find((line) => line.pipeline_id === run.id && line.loop === run.loop)?.version ?? Math.max(0, ...lines.map((line) => line.version ?? 0)) + 1;
}

const WORK: Record<StepName, (version: string) => string> = {
  write: () => "Claude is writing examples", check: () => "The new examples are being checked", approve: () => "The examples are being prepared", price: () => "The price is being worked out",
  train: (version) => `${version} is training`, export: (version) => `${version} is being saved as a file`, score: (version) => `${version} is being scored`,
  compare: (version) => `${version} is being compared`, propose: () => "Claude is reading the results",
};

/** The one thing to say about a run, and the one thing to do. */
export function nowOf(run: PipelineSummary, studio: Studio, data: Benchmark | null, pending?: number): Now {
  const href = `/run/?id=${run.id}`;
  const name = modelName(studio.models, run.model);
  const beside = besideOf(studio.pipelines, run);
  const training = beside.filter((one) => one.at === "train" && one.status === "running");
  const approved = studio.projects.find((entry) => entry.id === run.project)?.approved[run.writer] ?? 0;
  if (run.status === "waiting" && run.at === "approve")
    return { title: pending ? `${pending.toLocaleString("en-US")} new examples to read` : "New examples to read", text: "Read them, then approve them. Nothing trains before that.", action: { label: "Read the examples", href } };
  if (run.status === "waiting")
    return { title: `${name} is ready to train`, text: `Its ${approved.toLocaleString("en-US")} examples are approved. See the time and the price, then start it.`, action: { label: "See the price", href } };
  if (waitsForChoice(beside))
    return { title: `${inWords(beside.filter((one) => one.status === "done").length)} versions wait for your choice`, text: "They were trained side by side, and none is kept yet.", action: { label: "Compare them", href } };
  if (run.status === "running" && training.length > 1)
    return { title: `${namesOf(training.map((one) => versionOf(data, one)).sort((a, b) => a - b))} are training`, text: "They continue when this page is closed.", action: { label: "Follow them", href } };
  if (run.status === "running" && run.held_by)
    return { title: "Your run waits for its turn", text: `${run.held_by}. It then starts by itself.`, action: { label: "Open the run", href } };
  if (run.status === "running")
    return { title: run.at ? WORK[run.at](`Version ${versionOf(data, run)}`) : "The run is ending", text: "It continues when this page is closed.", action: { label: "Follow the run", href } };
  if (run.status === "failed") return { title: "The last run failed", text: "What was done before is kept. Open it to see why, and to resume.", action: { label: "Open the run", href } };
  if (run.status === "stopped") return { title: "The last run is stopped", text: "What was done before is kept. Open it to resume.", action: { label: "Open the run", href } };
  return { title: "Nothing waits for you", text: "The last run is finished.", action: { label: "Train a new version", href: "/new/" } };
}
