"use client";

import { useEffect, useRef, useState } from "react";
import { Axis, Button, Cell, Note, Notice, Paragraph, Plot, Row, Section, Table } from "@/components/kit";
import { Recipe } from "@/components/benchmark";
import { messageOf, post } from "@/lib/api";
import { count, minutes, percent } from "@/lib/format";
import { leftToWin } from "@/lib/path";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { Baseline, Model, Project, PromptCheck } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const FOLLOW_MS = 2_000;
const PLACE = "prompts";

/** What the best prompt leaves to win. The server chooses which of the three it is. */
function saidOf({ lines, best, room }: NonNullable<PromptCheck["result"]>): string {
  const top = lines.find((line) => line.name === best)!;
  const original = best === "original";
  return `${original ? "The original, with no prompt," : "The best prompt"} gets ${percent(top.score)} right, ${percent(top.low)} to ${percent(top.high)} with chance. ${leftToWin(room, original)}`;
}

/** Before a first training: the original and its prompts, on messages kept aside, free. It goes once the test has scored them. */
export function PromptsFirst({ project, model }: { project: Project; model: Model }) {
  const { off } = useStudio();
  const benchmark = useBenchmark().data;
  const { data: check, error, reload } = useLoaded<PromptCheck>(`/projects/${project.id}/prompts?model=${encodeURIComponent(model.id)}`);
  const [failed, setFailed] = useState("");
  const place = useRef<HTMLDivElement>(null);
  const busy = check?.status === "waiting" || check?.status === "running";
  const ready = check !== null;
  useEffect(() => { if (ready && window.location.hash === `#${PLACE}`) place.current?.scrollIntoView({ block: "center" }); }, [ready]);
  useEffect(() => {
    if (!busy || off) return;
    const timer = window.setInterval(() => void reload(), FOLLOW_MS);
    return () => window.clearInterval(timer);
  }, [busy, off, reload]);
  if (!benchmark || benchmark.lines.some((line) => line.model === model.id && line.kind !== "trained" && line.tests[benchmark.main_test])) return null;
  if (!check) return error ? <Notice tone="error">{error}</Notice> : null;
  const act = async (address: string) => {
    setFailed("");
    try {
      await post(`/projects/${project.id}/prompts${address}`, { model: model.id });
    } catch (problem) {
      setFailed(messageOf(problem));
    }
    await reload();
  };
  const { result, estimate } = check;
  const top = result?.lines.find((line) => line.name === result.best);
  const time = `${minutes(estimate.seconds)}`;
  const first = check.to_make && `First, ${check.to_make.download_gb > 0 ? `it downloads the original model (${check.to_make.download_gb.toFixed(1)} GB) and converts it into` : "it converts the original model into"} a file of about ${check.to_make.file_gb.toFixed(1)} GB, once. It stays on this Mac.`;
  return (
    <div id={PLACE} ref={place}>
      <Section title={result ? result.title : "Is training worth it?"}>
        <Paragraph>{result ? saidOf(result) : `A good prompt can be enough. This tries ${model.name} without training, on ${count(check.messages)} messages.`}</Paragraph>
        {result && (
          <Table label="Before training" least={0} columns={[{ label: "Set-up" }, { label: <Axis />, name: "Score with its range", width: "40%" }, { label: "Right", width: 72, end: true }]}>
            {result.lines.map((line) => <Row key={line.name} selected={line === top}><Cell wrap>{line.label}</Cell><Cell><Plot tight value={line.score} low={line.low} high={line.high} best={top!.score} /></Cell><Cell end num>{percent(line.score)}</Cell></Row>)}
          </Table>
        )}
        {first && !busy && <Paragraph>{first}</Paragraph>}
        {(failed || (check.status === "stopped" && check.reason)) && <Notice tone="error">{failed || check.reason}</Notice>}
        <div className="buttons end">
          {busy ? <Button onClick={() => void act("/stop")}>Stop</Button> : (!result || check.old || check.status === "stopped") && <Button disabled={off || check.cannot !== ""} onClick={() => void act("")}>{result ? "Measure again" : "Measure the prompts first"}</Button>}
          <span className="quiet" role="status">{busy ? (check.status === "waiting" && !check.phase ? "Waiting for this Mac" : check.phase || "Starting") : check.cannot || (result && !check.old ? "" : `${check.old ? "The examples changed since. " : ""}Free, on this Mac. ${estimate.measured ? `${time}, like the last one.` : `Estimated time: ${time}.`}`)}</span>
        </div>
        {result && <Note>{count(result.messages)} messages, kept aside from training.{check.simulated && " Simulated: these scores are made up."}</Note>}
        {result && result.best !== "original" && <Recipe data={benchmark} kind={result.best as Baseline} name="this prompt" open={result.room === "little"} />}
      </Section>
    </div>
  );
}
