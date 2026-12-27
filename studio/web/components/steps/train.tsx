"use client";

import { useEffect, useMemo, useState } from "react";
import { Ideas, usePanel } from "@/components/saphira";
import { Band, Headline, Live, LiveFacts, Says, State } from "@/components/live";
import { LossChart, markOf } from "@/components/loss-chart";
import { Cell, Loading, Notice, PlainButton, Row, Section, Table } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { eventsOf, Logs, savedAt, sinceLastStart } from "@/components/steps/events";
import { bestSoFar, type Curve, curveOf, headlineOf } from "@/lib/curves";
import { count, duration, errorOf, plural, size, upper, usd } from "@/lib/format";
import { messageOf, post } from "@/lib/api";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { Plan, RunEvent } from "@/lib/types";

type Trained = { kept_step: number; steps: number; validation_loss: number; last_validation_loss: number; planned_steps?: number; ended?: "all" | "patience" | "time" | "asked" };

/** Seconds since the last message, so that the clock keeps moving between two messages. */
function useSince(at: string | undefined, running: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [running]);
  return at && running ? Math.max(0, (now - Date.parse(at)) / 1000) : 0;
}

const LONG = 90;
const rest = (seconds: number) => (seconds <= 0 ? "A few minutes" : seconds > LONG ? `About ${Math.round(seconds / 60)} min` : `About ${Math.max(10, Math.ceil(seconds / 10) * 10)} s`);
const spoken = (seconds: number) => (seconds < 60 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`);

type SavedStep = { step: number; bytes: number };
/** The steps on this disk: the last one, to go on from, and the best one inside it. A finished run only keeps the step it uses. */
function savedOf(events: RunEvent[], loop: number, curve: Curve, trained: Trained | null): SavedStep[] {
  if (trained) return [{ step: trained.kept_step, bytes: 0 }];
  const last = eventsOf(events, loop, "train", "checkpoint").at(-1)?.payload;
  if (!last) return [];
  const best = bestSoFar(curve.checks.filter(([step]) => step <= last.step))?.[0] ?? last.step;
  return best === last.step ? [{ step: last.step, bytes: last.bytes ?? 0 }] : [{ step: best, bytes: last.kept_bytes ?? 0 }, { step: last.step, bytes: (last.bytes ?? 0) - (last.kept_bytes ?? 0) }];
}

function SavedSteps({ curve, steps, kept, state, onMake }: { curve: Curve; steps: SavedStep[]; kept?: number; state: "running" | "stopped" | "done"; onMake?: () => void }) {
  if (state === "done" || steps.length === 0) return null;
  const best = steps[0]!.step;
  const last = steps.at(-1)!.step;
  const sized = steps.some((entry) => entry.bytes > 0);
  const use = (step: number) => (step === (kept ?? best) ? `The model so far${step === last ? ", and going on" : ""}` : "Going on") + (state === "running" && step === last ? " if it stops" : "");
  return (
    <Section title="Saved steps">
      <Table label="Saved steps" look="saved" least={420} columns={[{ label: "Step", width: 72 }, { label: "Error on unseen", width: 176 }, { label: "Used for" }, ...(sized ? [{ label: "Space", width: 88, end: true }] : []), ...(onMake ? [{ label: "", name: "Actions", width: 140, end: true }] : [])]}>
        {steps.map((entry) => (
          <Row key={entry.step}>
            <Cell num>{count(entry.step)}</Cell>
            <Cell num>{curve.checks.filter(([step]) => step === entry.step).map(([, loss]) => errorOf(loss))}{entry.step === best && <span className="side-note">lowest</span>}</Cell>
            <Cell tone="quiet">{use(entry.step)}</Cell>
            {sized && <Cell end num>{entry.bytes > 0 ? size(entry.bytes) : ""}</Cell>}
            {onMake && <Cell end>{entry.step === best && <PlainButton onClick={onMake}>Make a version</PlainButton>}</Cell>}
          </Row>
        ))}
      </Table>
    </Section>
  );
}

export function TrainStep({ step, run, follow }: StepProps) {
  const [problem, setProblem] = useState("");
  const [read, setRead] = useState<number | null>(null);
  const { setPanel } = usePanel();
  const { data } = useBenchmark();
  const { project } = useStudio();
  const pipeline = run.pipeline!;
  const events = useMemo(() => sinceLastStart(run.events, step.loop, "train"), [run.events, step.loop]);
  const trained = step.status === "done" ? (step.outputs as unknown as Trained) : null;
  const until = trained?.steps ?? Infinity;
  const curve = useMemo(() => curveOf(eventsOf(events, step.loop, "train", "metric").map((event) => event.payload).filter((metric) => metric.step <= until)), [events, step.loop, until]);
  const samples = eventsOf(events, step.loop, "train", "sample").map((event) => event.payload).sort((a, b) => a.step - b.step);
  const phase = eventsOf(events, step.loop, "train", "phase").at(-1)?.payload.name;
  const plan = pipeline.steps.find((entry) => entry.loop === step.loop && entry.name === "price")?.outputs as Partial<Plan> | undefined;
  const running = step.status === "running";
  const halted = step.status === "stopped" || step.status === "failed";
  const simulated = pipeline.trainer === "fake";
  const onMac = plan?.settings?.gpu === "mac";
  const place = plan?.places?.find((entry) => entry.gpu === plan.settings?.gpu)?.name.replace("This Mac", "this Mac") ?? (onMac ? "this Mac" : "Modal");

  const timed = events.findLast((event) => "elapsed" in event.payload);
  const newest = timed?.payload as { elapsed?: number; usd?: number } | undefined;
  const elapsed = (newest?.elapsed ?? 0) + useSince(timed?.at, running && !simulated);
  const from = eventsOf(events, step.loop, "train", "resumed").at(-1)?.payload.step ?? 0;
  const [first, last] = [curve.steps.find((metric) => metric.step > from), curve.steps.at(-1)];
  const saved = savedAt(run.events, step.loop);
  const pace = last && first && last.step > first.step ? (last.elapsed - first.elapsed) / (last.step - first.step) : 0;
  const spent = running ? (newest?.usd ?? 0) : (step.cost?.gpu_usd ?? newest?.usd ?? 0);
  const most = plan?.worst_usd ?? 0;

  const own = data?.lines.find((line) => line.pipeline_id === pipeline.id && line.loop === step.loop);
  const version = own?.version ?? (data && project?.id === pipeline.project ? Math.max(0, ...data.lines.map((line) => line.version ?? 0)) + 1 : undefined);
  const ideas = running ? ["Is it learning, or memorizing?"] : own?.version !== undefined ? [`What does the curve of version ${own.version} say?`] : halted ? ["What does this curve say?"] : [];
  const keepsLast = trained && trained.kept_step === trained.steps;
  const planned = trained?.planned_steps ?? trained?.steps ?? 0;
  const checks = plural(plan?.settings?.patience ?? 0, "check");
  const cut = trained && trained.steps < planned ? trained.ended : undefined;
  const headline = halted ? (last ? `Stopped at step ${count(last.step)} of ${count(last.total)}.` : "Stopped before the first step.")
    : trained ? `${{ patience: "Stopped early", time: "Out of time", asked: "Ended", all: "Trained" }[cut ?? "all"]}. Step ${count(trained.kept_step)} is kept.`
      : last ? headlineOf(curve) : running ? `${phase ?? "Waiting for a machine"}.` : "Training is next.";
  const why = { patience: `The error on unseen examples didn’t fall at the last ${checks} during training, so it ended`, time: "It ended in time", asked: "You ended it" };
  const early = cut && cut !== "all" ? `${why[cut]} at step ${count(trained!.steps)} of ${count(planned)}. ` : "";
  const paid = simulated ? " Simulated dollars." : "";
  const text = halted ? [last && `It ran for ${spoken(elapsed)}${onMac ? "." : ` and cost ${usd(spent)}.`}`, saved > 0 ? `It can go on from step ${count(saved)}.` : "Training starts again from step 1."].filter(Boolean).join(" ") + (onMac ? "" : paid)
    : trained ? `${early}${early ? `${upper(duration(step.seconds))}` : `${count(trained.steps)} steps in ${duration(step.seconds)}`} on ${place}. ${onMac ? "Free." : `${usd(spent)} in total.${paid}`} Its error on unseen examples is ${errorOf(trained.validation_loss)}${keepsLast ? "." : errorOf(trained.validation_loss) === errorOf(trained.last_validation_loss) ? ", about the same as at the last step." : `, against ${errorOf(trained.last_validation_loss)} at the last step.`}`
      : last ? `Step ${count(last.step)} of ${count(last.total)} on ${place}. ${last.step < last.total ? `${rest((last.total - last.step) * pace)} left.` : "Saving the model."} ${onMac ? "Free." : `${usd(spent)} so far, ${usd(most)} at most.${paid}`}`
        : running ? "The curve starts with the first step." : "It starts when you approve the price.";
  const savedSteps = savedOf(events, step.loop, curve, trained);
  const make = async () => {
    setProblem("");
    try {
      await post(`/pipelines/${pipeline.id}/finish`);
      follow();
    } catch (failure) {
      setProblem(messageOf(failure));
    }
  };
  const now = read === null ? last : curve.steps.findLast((metric) => metric.step <= read);
  const kept = trained?.kept_step;
  const seen = samples.findLast((sample) => sample.step <= (read ?? kept ?? Infinity)) ?? samples[0];
  const said = !seen ? "" : seen.step === 0 ? "Before training, it answers" : `At step ${count(seen.step)}, it answers`;
  if (!run.loaded && !last) return <StepPage alone><Loading /></StepPage>;
  return (
    <StepPage alone band={last && <Band curve={curve} total={last.total} version={version} />}>
      <State><Headline>{headline}</Headline><p className="num">{text}</p></State>
      {last && (
        <Live
          chart={(
            <>
              <LossChart series={[{ name: "This version", own: true, curve }]} total={last.total} mark={markOf(curve, kept, halted)} saved={savedSteps.map((entry) => entry.step)} end={halted && last.step < last.total ? { step: last.step, label: "stopped" } : cut ? { step: trained!.steps, label: "stopped" } : undefined} label={`${headline} Error by step.`} onRead={setRead} />
              {now && <LiveFacts items={[
                [read === null ? (running ? "Time so far" : "Time") : `Time at step ${count(now.step)}`, duration(read === null ? (running ? elapsed : (trained ? step.seconds : now.elapsed)) : now.elapsed)],
                ["Speed", `${count(Math.round(now.tokens_per_second))} tokens/s`],
                ["Memory", `${now.memory_gb.toFixed(1)} GB`],
                ...(now.gpu_percent === null ? [] : [["Graphics card", `${now.gpu_percent}% busy`] as [string, string]]),
              ]} />}
              <SavedSteps curve={curve} steps={savedSteps} kept={kept} state={running ? "running" : halted ? "stopped" : "done"} onMake={halted ? () => void make() : undefined} />
              {problem && <Notice tone="error">{problem}</Notice>}
            </>
          )}
          beside={(
            <>
              {seen && <Says title={said} answers={seen.items} before={seen === samples[0] ? undefined : samples[0]!.items} />}
              {ideas.length > 0 && <Ideas questions={ideas} onPick={() => setPanel(true)} />}
            </>
          )}
        />
      )}
      <Logs events={events} loop={step.loop} step="train" title="Log" />
    </StepPage>
  );
}
