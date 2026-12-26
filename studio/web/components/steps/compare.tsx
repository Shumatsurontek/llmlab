"use client";

import { useState } from "react";
import { Results } from "@/components/benchmark";
import { Answer, Loading, Notice, Switch } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import type { Benchmark } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

export function CompareStep({ step, run }: StepProps) {
  const done = step.status === "done";
  const { data, error } = useLoaded<Benchmark>(done ? `/projects/${run.pipeline!.project}/benchmark` : "");
  const [chosen, setChosen] = useState("");
  const line = data?.lines.find((entry) => entry.pipeline_id === run.pipeline!.id && entry.loop === step.loop);
  const test = chosen || data?.main_test || "";
  return (
    <StepPage actions={data && <Switch label="Test" value={test} onChange={setChosen} options={data.tests.map((entry) => ({ value: entry.id, label: entry.name }))} />}>
      {error && <Notice tone="error">{error}</Notice>}
      {!done && <Answer title={step.status === "skipped" ? "Not compared on the tests" : "Not compared yet"}>The new version is compared with the original model and the best prompt, message by message.</Answer>}
      {done && !data && !error && <Loading />}
      {data && line && <Results key={test} data={data} test={test} focus={line.train_job} />}
    </StepPage>
  );
}
