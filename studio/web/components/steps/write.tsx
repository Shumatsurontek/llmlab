"use client";

import { useEffect, useState } from "react";
import { Answer, CodeBlock, Fold, MessageCell, Note, Notice, Progress, ReplyCell, Row, Section, Table } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { eventsOf } from "@/components/steps/events";
import { get, messageOf } from "@/lib/api";
import { count, duration, plural, usd } from "@/lib/format";
import type { Batch } from "@/lib/types";

const LATEST_CALLS = 4;
const LATEST_ROWS = 10;

export function WriteStep({ step, run }: StepProps) {
  const progress = eventsOf(run.events, step.loop, "write", "progress").map((event) => event.payload);
  const latest = progress.at(-1);
  const wanted = step.inputs as { examples?: number; calls?: number; focus?: string };
  const [batch, setBatch] = useState<Batch | null>(null);
  const [error, setError] = useState("");
  const { id, project, writer } = run.pipeline!;
  useEffect(() => {
    if (step.status !== "done") return;
    get<{ batches: Batch[] }>(`/projects/${project}/examples?writer=${writer}`)
      .then((answer) => setBatch(answer.batches.find((entry) => entry.id === `${id}-${step.loop}`) ?? null))
      .catch((problem) => setError(messageOf(problem)));
  }, [step.status, step.loop, id, project, writer]);

  const calls = latest?.total ?? wanted.calls ?? 0;
  const done = latest?.done ?? 0;
  const rows = progress.slice(-LATEST_CALLS).reverse().flatMap((entry) => entry.latest ?? []).slice(0, LATEST_ROWS);
  const finished = step.status === "done";
  const title = finished ? `${count(Number(step.outputs.received))} examples written` : step.status === "skipped" ? "No new examples" : `Writing ${count(wanted.examples ?? 0)} examples`;
  const text = finished
    ? [batch && `Written by ${batch.model}`, `in ${duration(step.seconds)}`, batch && batch.cost_usd > 0 && `for ${usd(batch.cost_usd)} of your Claude plan`].filter(Boolean).join(" ")
    : step.status === "skipped" ? "This version uses the examples you already have" : `${done} of ${calls} calls to Claude`;
  return (
    <StepPage>
      {error && <Notice tone="error">{error}</Notice>}
      <Answer title={title}>{text}.</Answer>
      {!finished && calls > 0 && <Progress label={title} done={done / calls} />}
      {wanted.focus && <Note>Asked for by the last proposal: {wanted.focus}</Note>}
      {rows.length > 0 && (
        <Section title="Latest">
          <Table label="Latest examples" least={0} columns={[{ label: "Message" }, { label: "Answer", width: 160 }]}>
            {rows.map((row, index) => <Row key={`${row.question}-${index}`}><MessageCell>{row.question}</MessageCell><ReplyCell>{row.answer}</ReplyCell></Row>)}
          </Table>
        </Section>
      )}
      {batch && <Fold title={`Prompt sent to ${batch.model}`}><CodeBlock>{batch.prompt}</CodeBlock></Fold>}
    </StepPage>
  );
}
