"use client";

import { useEffect, useMemo, useState } from "react";
import { Ideas, usePanel } from "@/components/saphira";
import { Band, Headline, Live, LiveFacts, Says, State } from "@/components/live";
import { LossChart, markOf } from "@/components/loss-chart";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { eventsOf, Logs, sinceLastStart } from "@/components/steps/events";
import { curveOf, headlineOf } from "@/lib/curves";
import { count, duration, usd } from "@/lib/format";
import { useBenchmark } from "@/lib/studio-context";
import type { Plan } from "@/lib/types";

type Trained = { kept_step: number; steps: number; validation_loss: number; last_validation_loss: number };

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

export function TrainStep({ step, run }: StepProps) {
  const [read, setRead] = useState<number | null>(null);
  const { setPanel } = usePanel();
  const { data } = useBenchmark();
  const pipeline = run.pipeline!;
  const events = useMemo(() => sinceLastStart(run.events, step.loop, "train"), [run.events, step.loop]);
  const curve = useMemo(() => curveOf(eventsOf(events, step.loop, "train", "metric").map((event) => event.payload)), [events, step.loop]);
  const samples = eventsOf(events, step.loop, "train", "sample").map((event) => event.payload).sort((a, b) => a.step - b.step);
  const phase = eventsOf(events, step.loop, "train", "phase").at(-1)?.payload.name;
  const trained = step.status === "done" ? (step.outputs as unknown as Trained) : null;
  const plan = pipeline.steps.find((entry) => entry.loop === step.loop && entry.name === "price")?.outputs as Partial<Plan> | undefined;
  const running = step.status === "running";
  const halted = step.status === "stopped" || step.status === "failed";
  const simulated = pipeline.trainer === "fake";
  const onMac = plan?.settings?.gpu === "mac";
  const place = plan?.places?.find((entry) => entry.gpu === plan.settings?.gpu)?.name.replace("This Mac", "this Mac") ?? (onMac ? "this Mac" : "Modal");

  const timed = events.findLast((event) => "elapsed" in event.payload);
  const newest = timed?.payload as { elapsed?: number; usd?: number } | undefined;
  const elapsed = (newest?.elapsed ?? 0) + useSince(timed?.at, running && !simulated);
  const [first, last] = [curve.steps[0], curve.steps.at(-1)];
  const pace = last && first && last.step > first.step ? (last.elapsed - first.elapsed) / (last.step - first.step) : 0;
  const spent = running ? (newest?.usd ?? 0) : (step.cost?.gpu_usd ?? newest?.usd ?? 0);
  const most = plan?.worst_usd ?? 0;

  const own = data?.lines.find((line) => line.pipeline_id === pipeline.id && line.loop === step.loop);
  const version = own?.version ?? Math.max(0, ...(data?.lines.map((line) => line.version ?? 0) ?? [])) + 1;
  const keepsLast = trained && trained.kept_step === trained.steps;
  const headline = halted ? (last ? `Stopped at step ${count(last.step)} of ${count(last.total)}.` : "Stopped before the first step.")
    : trained ? `Trained. Step ${count(trained.kept_step)} is kept.`
      : last ? headlineOf(curve) : running ? `${phase ?? "Waiting for a machine"}.` : "Training is next.";
  const paid = simulated ? " Simulated dollars." : "";
  const text = halted ? [last && `It ran for ${spoken(elapsed)}${onMac ? "." : ` and cost ${usd(spent)}.`}`, "Training starts again from step 1."].filter(Boolean).join(" ") + (onMac ? "" : paid)
    : trained ? `${count(trained.steps)} steps in ${duration(step.seconds)}, on ${place}. ${onMac ? "Free." : `${usd(spent)} in total.${paid}`} Its error on unseen examples is ${trained.validation_loss.toFixed(2)}${keepsLast ? "." : `, against ${trained.last_validation_loss.toFixed(2)} at the last step.`}`
      : last ? `Step ${count(last.step)} of ${count(last.total)} on ${place}. ${last.step < last.total ? `${rest((last.total - last.step) * pace)} left.` : "Saving the model."} ${onMac ? "Free." : `${usd(spent)} so far, ${usd(most)} at most.${paid}`}`
        : running ? "The curve starts with the first step." : "It starts when you approve the price.";
  const now = read === null ? last : curve.steps.findLast((metric) => metric.step <= read);
  const kept = trained?.kept_step;
  const seen = samples.findLast((sample) => sample.step <= (read ?? kept ?? Infinity)) ?? samples[0];
  const said = !seen ? "" : seen.step === 0 ? "Before training, it answers" : `At step ${count(seen.step)}, it answers`;
  return (
    <StepPage alone band={last && <Band curve={curve} total={last.total} version={version} />}>
      <State><Headline>{headline}</Headline><p className="num">{text}</p></State>
      {last && (
        <Live
          chart={(
            <>
              <LossChart series={[{ name: "This version", own: true, curve }]} total={last.total} mark={markOf(curve, kept)} label={`${headline} Error by step.`} onRead={setRead} />
              {now && <LiveFacts items={[
                [read === null ? (running ? "Time so far" : "Time") : `Time at step ${count(now.step)}`, duration(read === null ? (running ? elapsed : (trained ? step.seconds : now.elapsed)) : now.elapsed)],
                ["Speed", `${count(Math.round(now.tokens_per_second))} tokens/s`],
                ["Memory", `${now.memory_gb.toFixed(1)} GB`],
                ...(now.gpu_percent === null ? [] : [["Graphics card", `${now.gpu_percent}% busy`] as [string, string]]),
              ]} />}
            </>
          )}
          beside={(
            <>
              {seen && <Says title={said} answers={seen.items} before={seen === samples[0] ? undefined : samples[0]!.items} />}
              <Ideas questions={[running ? "Is it learning, or memorizing?" : `What does the curve of version ${version} say?`]} onPick={() => setPanel(true)} />
            </>
          )}
        />
      )}
      <Logs events={events} loop={step.loop} step="train" title="Log" />
    </StepPage>
  );
}
