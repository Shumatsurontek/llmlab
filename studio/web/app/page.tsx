"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { Composer, Ideas } from "@/components/saphira";
import { higherOf, highestOf, leadOf, promptOf } from "@/components/benchmark";
import { Big, Buttons, Columns, type Done, Painted, Race, Way, Work } from "@/components/home";
import { ButtonLink, Loading, Note, OutLink } from "@/components/kit";
import { Messages, Page } from "@/components/page";
import { useCurve } from "@/components/painting";
import { Examples, Starts } from "@/components/starts";
import { beforeTraining, count, duration, firstSentence, lasts, lower, modelName, perAnswer, percent, plural, sameClock, size, spanOf, usd } from "@/lib/format";
import { nowOf, versionOf } from "@/lib/now";
import { besideOf, firstRun } from "@/lib/runs";
import { inSmallWords } from "@/lib/side";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { Benchmark, BenchmarkLine, Pipeline, PipelineSummary, Plan, Project, Proposal, Step, StepName, Studio } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";
import { CHOSEN_ON_TEST } from "@/lib/setups";
import { scoreOf, shortGap } from "@/lib/verdict";

const ASKED_FOR = 150;

const sizeOf = (studio: Studio, model: string) => Number.parseFloat(studio.models.find((entry) => entry.id === model)?.parameters ?? "0");

function headingOf(run: PipelineSummary, studio: Studio, data: Benchmark, latest: BenchmarkLine | undefined): string {
  if (run.status !== "running" && run.status !== "waiting") return "The last run";
  const beside = besideOf(studio.pipelines, run).length;
  if (beside > 1) return `Version ${versionOf(data, run)}, one of ${inSmallWords(beside)} side by side`;
  if (!latest || latest.model === run.model) return latest?.pipeline_id === run.id && latest.loop === run.loop ? `The run of version ${latest.version}` : `Next, version ${versionOf(data, run)}`;
  const [before, after] = [sizeOf(studio, latest.model), sizeOf(studio, run.model)];
  return `Next, ${after < before ? "a smaller" : after > before ? "a larger" : "another"} model: ${modelName(studio.models, run.model)}`;
}

/** What the run has done so far, from its own steps, then what it does or waits for now. */
function workOf(run: Pipeline, studio: Studio, progress: string): Done[] {
  const beside = studio.pipelines.some((entry) => entry.id === run.id && entry.group !== null);
  const own = run.steps.filter((step) => step.loop === run.loop);
  const costs = (step: Step) => [duration(step.seconds), step.cost && step.cost.claude_usd > 0 ? usd(step.cost.claude_usd) : "", step.cost && step.cost.gpu_usd > 0 ? usd(step.cost.gpu_usd) : ""].filter(Boolean).join(", ");
  const who = run.writer === "claude" ? "Claude" : "The simulation";
  const plan = own.find((step) => step.name === "price")?.outputs as Partial<Plan> | undefined;
  const data = own.find((step) => step.name === "approve")?.outputs as { train?: number; approved_now?: number; approved_by_person?: number; left_out?: number } | undefined;
  const place = plan?.places?.find((entry) => entry.gpu === plan.settings?.gpu)?.name.replace("This Mac", "this Mac") ?? "";
  const left = data?.left_out ? <> The <OutLink href={`/run/?id=${run.id}&loop=${run.loop}&step=approve&view=doubtful`}>{count(data.left_out)} doubtful {data.left_out === 1 ? "one" : "ones"}</OutLink> stayed out</> : null;
  const said: Record<StepName, { done: (step: Step) => React.ReactNode; now: (step: Step) => React.ReactNode }> = {
    write: { done: (step) => `${who} wrote ${count(Number(step.outputs.received ?? 0))} examples`, now: (step) => `${who} ${step.status === "running" ? "is writing" : "writes"} ${count(Number(step.inputs.examples ?? 0))} examples` },
    check: { done: (step) => `Checked them against the ${count(Number(step.inputs.test_questions ?? 0))} test messages`, now: () => "Checking the examples" },
    approve: { done: () => (data?.approved_now ? <>{data.approved_by_person ? "You approved" : "Checked automatically, kept"} {count(data.approved_now)}.{left}</> : `Uses the ${count(data?.train ?? 0)} examples you have`), now: () => "New examples to read" },
    price: { done: () => (plan?.worst_usd ? `You approved up to ${usd(plan.worst_usd)}${beside ? " for it" : ""}` : "You started it, free"), now: () => `Ready to train on ${count(data?.train ?? 0)} examples, on ${place}` },
    train: { done: (step) => `Trained, step ${count(Number(step.outputs.kept_step ?? 0))} is kept`, now: () => `Training${progress}` },
    export: { done: (step) => `Saved as one file of ${size(Number(step.outputs.bytes ?? 0))}`, now: () => "Saving it as one file" },
    score: { done: () => "Scored its answers", now: () => "Scoring its answers, on this Mac" },
    compare: { done: (step) => `Compared it with the ${(step.outputs as { tests?: { best?: string }[] }).tests?.every((test) => test.best) ? "best" : "plain"} prompt`, now: () => "Comparing it with the prompts" },
    propose: { done: (step) => <><OutLink href={`/run/?id=${run.id}&loop=${step.loop}&step=propose`}>{(step.outputs as Partial<Proposal>).action === "stop" ? "Claude advises to stop here" : "Claude proposed the next version"}</OutLink></>, now: () => "Claude is reading the results" },
  };
  return own.flatMap((step): Done[] => {
    if (step.status === "todo" || (step.status === "skipped" && step.name !== "approve")) return [];
    const { done, now } = said[step.name];
    if (step.status === "done" || step.status === "skipped") return [{ icon: "check", text: done(step), cost: step.name === "approve" || step.name === "price" || step.name === "compare" ? "" : costs(step) }];
    const waits = step.name === "price" && plan?.expected_seconds ? `${lasts(spanOf({ ...plan, expected_seconds: plan.expected_seconds }))}, ${plan.worst_usd ? `up to ${usd(plan.worst_usd)}` : "free"}` : "";
    return [{ icon: step.status === "waiting" ? "eye" : step.status === "running" ? "dots" : "cross", text: now(step), cost: waits, now: true }];
  });
}

/** A player is judged on whole games. The next call stays on the pages that give the details. */
function LatestPlayer({ line, newer }: { line: BenchmarkLine; newer: boolean }) {
  const games = line.games!;
  return (
    <section>
      <h2>{line.label}, {newer ? "the latest tested" : "the latest"}</h2>
      {games.played && <Big value={`${games.won} of ${games.of}`}>whole games won, and the original won {games.original}</Big>}
      <Note>{games.said}. {line.lost?.fell} {line.flattered && "This score may be flattered."}</Note>
      <Buttons><ButtonLink href={`/models/?version=${line.version}`}>Talk to it</ButtonLink><ButtonLink href="/benchmark/?view=versions">See the benchmark</ButtonLink></Buttons>
    </section>
  );
}

function Latest({ data, line }: { data: Benchmark; line: BenchmarkLine }) {
  const test = data.tests.find((entry) => entry.id === data.main_test)!;
  const verdict = line.verdicts[test.id];
  const best = data.lines.find((entry) => entry.model === line.model && entry.kind === verdict?.best);
  const newer = data.lines.some((entry) => (entry.version ?? 0) > line.version!);
  if (data.game) return <LatestPlayer line={line} newer={newer} />;
  const racer = (entry: BenchmarkLine, name: string, own: boolean) => {
    const found = entry.tests[test.id]!;
    return { name, own, score: found.metrics[data.main_metric]!, low: found.low, high: found.high, each: sameClock(found, line.tests[test.id]!) ? `${perAnswer(found, test.questions)} each` : "timed another way" };
  };
  return (
    <section>
      <h2>{line.label}, {newer ? "the latest tested" : "the latest"}</h2>
      <Big value={percent(scoreOf(line, test.id, data.main_metric)!)}>on the {lower(test.name)}, {test.questions} messages</Big>
      <Race racers={[racer(line, line.label, true), ...(best ? [racer(best, "Best prompt, same model", false)] : [])]} />
      {verdict && best && <Note>{shortGap(verdict.versus, line.lost, promptOf(data, line.model))} {highestOf(data, test.id, line)} {verdict.chosen_on === "test" && CHOSEN_ON_TEST} {line.changed[test.id]} {line.flattered ? "This score may be flattered." : firstSentence(test.caution)[0]}</Note>}
      {line.so_far[test.id] && <Note>{line.so_far[test.id]}. {higherOf(data, test.id, line)} {line.lost?.fell} {highestOf(data, test.id, line)}</Note>}
      <Buttons><ButtonLink href={`/models/?version=${line.version}`}>Talk to it</ButtonLink><ButtonLink href="/benchmark/">See the benchmark</ButtonLink></Buttons>
    </section>
  );
}

function Home({ studio, project, data }: { studio: Studio; project: Project; data: Benchmark }) {
  const router = useRouter();
  const { lead } = leadOf(data, data.main_test);
  const run = firstRun(studio.pipelines);
  const detail = useLoaded<Pipeline>(run ? `/pipelines/${run.id}` : "");
  const again = detail.reload;
  useEffect(() => void again(), [studio, again]);
  const training = run?.at === "train" && run.status === "running" ? run : undefined;
  const last = useCurve(training?.id, training?.loop, studio)?.steps.at(-1);

  const pipeline = detail.data;
  const step = (name: StepName) => pipeline?.steps.find((entry) => entry.loop === pipeline.loop && entry.name === name);
  const now = run && nowOf(run, studio, data, Number(step("check")?.outputs.pending ?? 0));
  const proposal = step("propose");
  const offered = run?.status === "done" && proposal?.status === "done" && pipeline?.next_version && !pipeline.next_version.refusal && (proposal.outputs as Partial<Proposal>).action === "run";
  const [title, action] = offered ? ["Claude proposes the next version", { label: "Read the proposal", href: `/run/?id=${run.id}&loop=${pipeline.loop}&step=propose` }]
    : now ? [now.title, now.action] : ["Train your first version", { label: "Train a new version", href: "/new/" }];
  const wrong = lead?.tests[data.main_test]?.wrong ?? 0;
  const weak = (lead?.aside?.weak ?? []).map((topic) => lower(project.topics[topic] ?? topic)).join(" and ");
  const ideas = [
    ...(lead && wrong > 0 ? [`Why did ${lower(lead.label)} get ${plural(wrong, "message")} wrong?`] : []),
    ...(weak && project.writable ? [`Plan ${ASKED_FOR} examples on ${weak}`] : []),
  ];
  if (run && !detail.data && !detail.error) return <Page title="Home"><Loading /></Page>;
  const working = run && (run.status !== "done" || !lead);
  return (
    <>
      {lead && <Painted version={lead} />}
      <Way plain={!lead} title={`${title}.`} action={<ButtonLink kind="main" href={action.href}>{action.label}</ButtonLink>}>
        <Messages whenOff="A training or a scoring in progress continues without it." />
        <Composer fresh label="Ask about your versions, scores or settings" button="Ask Saphira" onSent={() => router.push("/saphira/")} />
        <Ideas questions={ideas} />
      </Way>
      <Columns plain={!lead}>
        {(working || !run) && <section>
          {working && pipeline && <Work title={headingOf(run, studio, data, lead)} items={workOf(pipeline, studio, last ? `, step ${count(last.step)} of ${count(last.total)}` : "")} />}
          {!run && <Note>{beforeTraining(project)}</Note>}
        </section>}
        {lead && <Latest data={data} line={lead} />}
      </Columns>
    </>
  );
}

/** Nothing made here yet: the ways to begin, then the examples that come with the studio. */
const First = () => <><Messages /><Starts><Examples /></Starts></>;

export default function HomePage() {
  const { studio, project, empty, error, reload } = useStudio();
  const { data, error: unread } = useBenchmark();
  useEffect(() => void reload(), [reload]);
  if (studio && empty) return <First />;
  if (!studio || !project || !data) return <Page title="Home">{unread && !error ? <Note>{unread}</Note> : !error && <Loading />}</Page>;
  return <Home studio={studio} project={project} data={data} />;
}
