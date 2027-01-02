"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Check, Minus, Pause, Square, X } from "lucide-react";
import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { Answer, Button, ButtonLink, Confirm, Loading, Notice, Switch } from "@/components/kit";
import { Page, RunFrameContext, StepPage } from "@/components/page";
import { SideBySidePage, type SidePart } from "@/components/side-by-side";
import { PARTS, STEP_VIEWS } from "@/components/steps";
import { MISTAKE_TITLES, MISTAKE_VIEWS } from "@/components/steps/mistakes";
import { eventsOf, savedAt } from "@/components/steps/events";
import { messageOf, post } from "@/lib/api";
import { useStudio } from "@/lib/studio-context";
import { count, ended, ordinal, usd } from "@/lib/format";
import { endOf, stoppedEarly } from "@/lib/mistakes";
import { TITLE } from "@/lib/preview";
import { asideHref } from "@/lib/setups";
import type { Comparison, Pipeline, Plan, RunEvent, Step, StepName } from "@/lib/types";
import { type Run, useRun } from "@/lib/use-run";

const WORKING = ["running", "waiting"];
const MACHINE_STEPS = ["train", "export", "score"];
const ICON = 14;
const UNKNOWN_SHARE = 0.25;

/** The step the run is at, or the best score once everything is finished. */
function currentStep(pipeline: Pipeline): Step {
  const own = pipeline.steps.filter((step) => step.loop === pipeline.loop);
  const next = own.find((step) => step.status !== "done" && step.status !== "skipped");
  if (next) return next;
  if (pipeline.config.mistakes) return endOf(pipeline)!;
  const compared = pipeline.steps.filter((step) => step.name === "compare" && step.status === "done").at(-1);
  const best = (compared?.outputs as Partial<Comparison> | undefined)?.best_loop;
  return pipeline.steps.find((step) => step.name === "score" && step.loop === best) ?? own.findLast((step) => step.status === "done") ?? own.at(-1)!;
}

/** How far a running step is, when it says so. */
function shareOf(step: Step, events: RunEvent[]): number {
  const metric = eventsOf(events, step.loop, step.name, "metric").at(-1)?.payload;
  if (metric) return metric.step / metric.total;
  const progress = eventsOf(events, step.loop, step.name, "progress").at(-1)?.payload;
  return progress && progress.total > 0 ? progress.done / progress.total : UNKNOWN_SHARE;
}

function Ring({ share }: { share: number }) {
  return (
    <svg width={ICON} height={ICON} viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth={2} role="img" aria-label={`${Math.round(share * 100)}% done`}>
      <circle cx={7} cy={7} r={5.5} opacity={0.25} />
      <circle cx={7} cy={7} r={5.5} pathLength={100} strokeDasharray={`${share * 100} 100`} transform="rotate(-90 7 7)" />
    </svg>
  );
}

function StepIcon({ step, events }: { step: Step; events: RunEvent[] }) {
  switch (step.status) {
    case "done": return <Check size={ICON} aria-label="Done" />;
    case "skipped": return <Minus size={ICON} aria-label="Skipped" />;
    case "running": return <Ring share={shareOf(step, events)} />;
    case "waiting": return <Pause size={ICON} aria-label="Waiting for you" />;
    case "failed": return <X size={ICON} aria-label="Failed" />;
    case "stopped": return <Square size={ICON - 2} aria-label="Stopped" />;
    default: return null;
  }
}

/** Once over, the file and the comparison are read in Models and in Benchmark. Their old addresses still open. */
const READ_ELSEWHERE: StepName[] = ["export", "compare"];
const isOver = (step: Step) => step.status === "done" || step.status === "skipped";

/** Five parts, then the steps inside the open one when there are several. A part opens on what matters in it now. */
function usePlaces(pipeline: Pipeline, active: Step, events: RunEvent[]) {
  const { studio } = useStudio();
  const here = useRef<HTMLAnchorElement>(null);
  const titles = Object.fromEntries((studio?.steps ?? []).map((step) => [step.name, step.title]));
  const own = pipeline.steps.filter((step) => step.loop === active.loop);
  const learns = Boolean(pipeline.config.mistakes), stopped = stoppedEarly(pipeline);
  const gone = (step: Step) => READ_ELSEWHERE.includes(step.name) && isOver(step) && !(learns && step.name === "compare");
  const parts = PARTS.filter((part) => !learns || !part.steps.includes("propose")).map((part) => ({ ...part, steps: part.steps.map((name) => own.find((step) => step.name === name)!) }));
  const open = parts.find((part) => part.steps.includes(active)) ?? parts.at(-1)!;
  const reached = open.steps.filter((step) => step.status !== "todo" && !(stopped && step.status === "skipped") && (step === active || !gone(step)));
  const link = (step: Step) => `/run/?id=${pipeline.id}&loop=${step.loop}&step=${step.name}`;
  useEffect(() => { here.current?.scrollIntoView({ block: "nearest", inline: "center" }); }, [open.title]);
  return {
    parts: (
      <nav className="tabs steps" aria-label="Parts of this run">
        {parts.map((part) => {
          const busy = part.steps.find((step) => !isOver(step) && step.status !== "todo");
          const read = part.steps.filter((step) => !gone(step));
          const last = read.findLast((step) => step.status === "done") ?? read.findLast((step) => step.status === "skipped");
          const target = stopped && part.steps.every((step) => step.status === "skipped") ? undefined : busy ?? last;
          const state = busy ?? (part.steps.every(isOver) ? last : undefined);
          const content = <>{state && <StepIcon step={state} events={events} />}{part.title}</>;
          return target
            ? <Link key={part.title} ref={part === open ? here : undefined} className="tab" data-status={state?.status} href={link(target)} aria-current={part === open ? "step" : undefined}>{content}</Link>
            : <span key={part.title} className="tab" aria-disabled="true">{content}</span>;
        })}
      </nav>
    ),
    inside: reached.length > 1 && (
      <nav className="inside" aria-label={`Steps of ${open.title}`}>
        {reached.map((step) => <Link key={step.name} href={link(step)} aria-current={step === active ? "step" : undefined}>{(learns && MISTAKE_TITLES[step.name]) || (titles[step.name] ?? "")}</Link>)}
      </nav>
    ),
  };
}

function StopButton({ pipeline, saved, onDone, onProblem }: { pipeline: Pipeline; saved: number; onDone: () => void; onProblem: (text: string) => void }) {
  const [stopping, setStopping] = useState(false);
  const busy = pipeline.steps.find((step) => step.status === "running" && MACHINE_STEPS.includes(step.name));
  const waiting = pipeline.status === "waiting";
  const stop = async () => {
    setStopping(true);
    try {
      const answer = await post<{ gpu_off: boolean; detail: string }>(`/pipelines/${pipeline.id}/stop`);
      onProblem(answer.gpu_off ? "" : answer.detail);
    } catch (problem) {
      onProblem(messageOf(problem));
    }
    setStopping(false);
    onDone();
  };
  return (
    <Confirm
      title={waiting ? "Cancel this run?" : busy?.name === "train" ? "Stop this training?" : "Stop this run?"} action={waiting ? "Cancel the run" : "Stop"} keep={waiting ? "Go back" : busy?.name === "train" ? "Keep training" : "Keep going"} onConfirm={() => void stop()}
      danger={busy?.name === "train"}
      trigger={<Button kind={busy?.name === "train" ? "danger" : undefined} disabled={stopping}>{stopping ? "Stopping…" : waiting ? "Cancel" : "Stop"}</Button>}
    >
      {busy?.name === "train" ? (saved > 0 ? `You can resume from step ${count(saved)}, the last one saved.` : "Nothing is saved yet: it would start again from step 1. Your examples are kept.") : "What is already done is kept, and you can resume later."}
    </Confirm>
  );
}

/** What was paid is spent, so more money needs a new yes, on the price page. */
function againOf(now: Step, plan: Partial<Plan>, saved: number): string {
  if (now.name !== "train") return "Resume";
  if (!plan.worst_usd) return saved > 0 ? `Resume from step ${count(saved)}, free` : "Start again, free";
  return now.cost && now.cost.gpu_usd > 0 ? (saved > 0 ? "See the price to go on" : "See the price again") : `${saved > 0 ? "Resume" : "Start again"}, up to ${usd(plan.worst_usd)}`;
}

function RunView({ id }: { id: string }) {
  const run = useRun(id);
  const query = useSearchParams();
  if (!run.pipeline) return <Page title="Training">{run.error ? <Notice tone="error">{run.error}</Notice> : <Loading />}</Page>;
  const { pipeline } = run;
  const asked = query.get("step") as StepName | null;
  const priced = pipeline.steps.find((step) => step.loop === pipeline.loop && step.name === "price")!;
  const alone = !pipeline.group || (pipeline.kept && !query.has("compare")) || (asked !== null && BEFORE_THE_PRICE.includes(asked)) || (priced.status === "waiting" && (asked === null || asked === "price"));
  if (!alone) return <SideBySidePage key={pipeline.group} id={id} groupId={pipeline.group!} part={asked && PART_OF[asked] ? PART_OF[asked] : null} />;
  return <OpenRun run={run} pipeline={pipeline} />;
}

const BEFORE_THE_PRICE: StepName[] = ["write", "check", "approve"];
const PART_OF: Partial<Record<StepName, SidePart>> = { price: "price", train: "train", export: "score", score: "score", compare: "score" };

function OpenRun({ run, pipeline }: { run: Run; pipeline: Pipeline }) {
  const { online, refresh } = run;
  const { id } = pipeline;
  const { studio, reload, off, project, game, choose } = useStudio();
  const router = useRouter();
  const query = useSearchParams();
  const [problem, setProblem] = useState("");
  useEffect(() => { if (game || (project && project.id !== pipeline.project)) choose(pipeline.project); }, [game, project, pipeline.project, choose]);
  const follow = useCallback(() => {
    router.push(`/run/?id=${id}`);
    void refresh();
    document.querySelector<HTMLElement>("#content h1")?.focus();
  }, [router, id, refresh]);

  const pulse = pipeline.steps.map((step) => step.status + (step.cost?.gpu_usd ?? 0)).join();
  const charged = Math.floor(run.events.length / 25);
  useEffect(() => void reload(), [reload, pulse, charged]);
  useEffect(() => { if (!online) void reload(); }, [online, reload]);
  const waiting = pipeline.status === "waiting";
  useEffect(() => {
    document.title = waiting ? `● Your turn, ${TITLE}` : TITLE;
    return () => { document.title = TITLE; };
  }, [waiting]);

  const now = currentStep(pipeline);
  const active = pipeline.steps.find((step) => step.loop === Number(query.get("loop")) && step.name === query.get("step")) ?? now;
  const View = (pipeline.config.mistakes && MISTAKE_VIEWS[active.name]) || STEP_VIEWS[active.name];
  const { parts, inside } = usePlaces(pipeline, active, run.events);
  const plan = pipeline.steps.find((step) => step.loop === now.loop && step.name === "price")!.outputs as Partial<Plan>;
  const [trained, scored] = (["train", "score"] as const).map((name) => pipeline.steps.find((step) => step.loop === active.loop && step.name === name));
  const resume = async () => {
    setProblem("");
    try {
      await post(`/pipelines/${id}/resume`);
      follow();
    } catch (failure) {
      setProblem(messageOf(failure));
      void refresh();
    }
  };
  const saved = savedAt(run.events, now.loop);
  const working = WORKING.includes(pipeline.status);
  const link = run.events.findLast((event) => event.loop === active.loop && event.step === active.name && event.type === "connection");
  const unreachable = online && active.status === "running" && link?.type === "connection" && !link.payload.online;
  const halted = pipeline.status === "failed" || pipeline.status === "stopped";
  const phase = eventsOf(run.events, now.loop, now.name, "phase").at(-1)?.payload.name ?? "";
  const paused = pipeline.status === "running" && phase.startsWith("Paused") ? phase : "";
  const actions = (
    <>
      {pipeline.loop > 1 && <Switch label="Version of this run" value={String(active.loop)} onChange={(loop) => router.push(`/run/?id=${id}&loop=${loop}&step=${active.name}`)} options={Array.from({ length: pipeline.loop }, (_, index) => ({ value: String(index + 1), label: ordinal(index + 1) }))} />}
      {pipeline.kept && <ButtonLink href={`/run/?id=${id}&compare=1&step=score`}>See the comparison</ButtonLink>}
      {(working || pipeline.gpu_unconfirmed) && (!pipeline.group || pipeline.kept || waiting) && <StopButton pipeline={pipeline} saved={saved} onDone={() => void refresh()} onProblem={setProblem} />}
      {active !== now && working && <Button onClick={follow}>{waiting ? (now.name === "price" ? "See the price" : "Read the examples") : "Follow the run"}</Button>}
      {active.name === "train" && scored?.status === "done" && <ButtonLink kind="main" href={`/run/?id=${id}&loop=${active.loop}&step=score`}>See the score</ButtonLink>}
      {pipeline.status === "done" && !stoppedEarly(pipeline) && active.name !== "train" && active.name !== "compare" && active.name !== "propose" && active.name !== "export" && <ButtonLink kind="main" href={pipeline.config.score_tests ? "/benchmark/" : asideHref(trained?.inputs.data_version as number | undefined)}>See the benchmark</ButtonLink>}
    </>
  );
  const notices = (
    <>
      {!online && !off && <Notice tone="error">Connection lost. The run continues without this page, which catches up when it is back.</Notice>}
      {unreachable && <Notice tone="error">The studio can&apos;t reach the training machine and keeps trying. The job continues there, up to its time limit, and its result is kept.</Notice>}
      {paused && <Notice tone="waits">{paused}</Notice>}
      {halted && <Notice tone={pipeline.status === "failed" ? "error" : "quiet"} action={<Button kind="main" onClick={() => void resume()}>{againOf(now, plan, saved)}</Button>}>{ended(now.error || pipeline.reason)} {now.name === "train" ? "Your examples are kept." : "What was done before is kept."}</Notice>}
      {problem && <Notice tone="error">{problem}</Notice>}
      {active.status === "skipped" && active.error && <Notice tone="quiet">{active.error}</Notice>}
    </>
  );
  return (
    <RunFrameContext value={{ tabs: parts, inside, notices, actions }}>
      {pipeline.held_by && active === now
        ? <StepPage><Answer title="Your run waits for its turn">{pipeline.held_by}. It then starts by itself.</Answer></StepPage>
        : <View key={`${active.loop}-${active.name}`} step={active} run={run} follow={follow} />}
    </RunFrameContext>
  );
}

function FromQuery() {
  const id = useSearchParams().get("id");
  return id ? <RunView key={id} id={id} /> : <Page title="Training"><Notice tone="error">This address names no run.</Notice></Page>;
}

export default function RunPage() {
  return <Suspense><FromQuery /></Suspense>;
}
