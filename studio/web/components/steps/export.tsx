"use client";

import { useState } from "react";
import { Answer, Button, CodeBlock, Section, TextButton } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { eventsOf, Logs } from "@/components/steps/events";
import { duration, size } from "@/lib/format";
import { unfinished } from "@/lib/verdict";

const COPIED_MS = 1500;

export function ExportStep({ step, run }: StepProps) {
  const [copied, setCopied] = useState(false);
  const phase = eventsOf(run.events, step.loop, "export", "phase").at(-1);
  const made = step.outputs as { path?: string; bytes?: number; simulated?: boolean };
  const command = `llama-cli -m "${made.path}" --jinja --temp 0.1 --top-k 50 --repeat-penalty 1.0`;
  const copy = async () => {
    await navigator.clipboard.writeText(command);
    setCopied(true);
    window.setTimeout(() => setCopied(false), COPIED_MS);
  };
  const done = step.status === "done";
  return (
    <StepPage actions={done && <Button kind="main" asChild><a href={`/api/pipelines/${run.pipeline!.id}/loops/${step.loop}/model.gguf`} download>Save a copy</a></Button>}>
      {done
        ? <Answer title="The model file is on this Mac">{made.simulated ? "Simulated file: it holds no model." : `One GGUF file of ${size(made.bytes ?? 0)}, made in ${duration(step.seconds)}. It works offline, in the studio or in any app that reads GGUF.`}</Answer>
        : <Answer title={unfinished(step.status, "The model file", phase?.payload.name)}>The training is merged into the original model, then saved as one GGUF file on this Mac.</Answer>}
      {done && <Section title="Use it with llama.cpp" aside={<TextButton onClick={() => void copy()}>{copied ? "Copied" : "Copy"}</TextButton>}><CodeBlock>{command}</CodeBlock></Section>}
      <Logs events={run.events} loop={step.loop} step="export" />
    </StepPage>
  );
}
