"use client";

import { useEffect } from "react";
import { Answer, ButtonLink, Cell, Empty, Loading, PickCell, Row, Table, Turning } from "@/components/kit";
import { Page } from "@/components/page";
import { day, METHOD_NAMES, percent, plural, shortModel } from "@/lib/format";
import { nowOf, openRun } from "@/lib/now";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { PipelineStatus, PipelineSummary } from "@/lib/types";

const STATES: Record<PipelineStatus, string> = { running: "Running", waiting: "Waiting for you", stopped: "Stopped", failed: "Failed", done: "Done" };

export default function TrainingPage() {
  const { studio, error, reload } = useStudio();
  const { data } = useBenchmark();
  useEffect(() => void reload(), [reload]);
  if (!studio) return <Page title="Training">{!error && <Loading />}</Page>;
  const runs = studio.pipelines;
  if (runs.length === 0) return <Page title="Training"><Empty title="No run yet" action={<ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>}>Claude writes examples, you approve them, and you see the price before anything starts.</Empty></Page>;
  const project = studio.projects[0]!;
  const test = project.tests.find((entry) => entry.id === project.main_test)!;
  const open = openRun(studio) ?? (runs[0]!.status === "done" ? undefined : runs[0]);
  const said = open && nowOf(open, studio, data);
  const last = runs[0]!;
  const isOpen = (run: PipelineSummary) => Number(run.status === "running" || run.status === "waiting");
  const listed = runs.toSorted((a, b) => isOpen(b) - isOpen(a));
  const scoreOf = (run: PipelineSummary) => (run.score === null ? "–" : percent(run.score));
  return (
    <Page title="Training" actions={said ? <><ButtonLink href="/new/">Train a new version</ButtonLink><ButtonLink kind="main" href={said.action.href}>Open the run</ButtonLink></> : <ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>}>
      {said ? <Answer title={said.title}>{said.text}</Answer> : <Answer title={`The last run is finished${last.score === null ? "" : `, with ${percent(last.score)} on the ${test.name.toLowerCase()}`}`}>Started {day(last.created_at)}.</Answer>}
      <Table label="Runs" pick tall top least={840} columns={[{ label: "Started" }, { label: "Model", width: 200 }, { label: "Method", width: 136 }, { label: "Versions", width: 112 }, { label: "State", width: 160 }, { label: test.name, width: 112, end: true }]}>
        {listed.map((run) => (
          <Row key={run.id}>
            <PickCell href={`/run/?id=${run.id}`}>{day(run.created_at)}</PickCell>
            <Cell tone="quiet">{shortModel(run.model)}</Cell>
            <Cell tone="quiet">{METHOD_NAMES[run.method]}</Cell>
            <Cell tone="quiet">{plural(run.loop, "version")}</Cell>
            <Cell tone={run.status === "waiting" ? undefined : "quiet"}>{run.status === "waiting" && <Turning />}{STATES[run.status]}</Cell>
            <Cell end num>{scoreOf(run)}</Cell>
          </Row>
        ))}
      </Table>
    </Page>
  );
}
