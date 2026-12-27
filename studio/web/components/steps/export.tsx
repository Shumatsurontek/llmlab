"use client";

import { Answer, Button } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { eventsOf, Logs } from "@/components/steps/events";
import { duration, size } from "@/lib/format";
import { unfinished } from "@/lib/verdict";

export function ExportStep({ step, run }: StepProps) {
  const phase = eventsOf(run.events, step.loop, "export", "phase").at(-1);
  const made = step.outputs as { bytes?: number; simulated?: boolean };
  const done = step.status === "done";
  return (
    <StepPage actions={done && <Button kind="main" asChild><a href={`/api/pipelines/${run.pipeline!.id}/loops/${step.loop}/model.gguf`} download>Save a copy</a></Button>}>
      {done
        ? <Answer title="The model file is on this Mac">{made.simulated ? "Simulated file: it holds no model." : `One GGUF file of ${size(made.bytes ?? 0)}, made in ${duration(step.seconds)}. It works offline, in the studio or in any app that reads GGUF.`}</Answer>
        : <Answer title={unfinished(step.status, "The model file", phase?.payload.name)}>The training is merged into the original model, then saved as one GGUF file on this Mac.</Answer>}
      <Logs events={run.events} loop={step.loop} step="export" />
    </StepPage>
  );
}
