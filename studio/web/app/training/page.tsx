"use client";

import { useEffect, useState } from "react";
import { Answer, ButtonLink, Cell, Empty, Loading, More, PickCell, Row, Table, Turning } from "@/components/kit";
import { Page } from "@/components/page";
import { beforeTraining, day, METHOD_NAMES, percent, plural, modelName } from "@/lib/format";
import { nowOf, openRun } from "@/lib/now";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { PipelineStatus, PipelineSummary } from "@/lib/types";

const STATES: Record<PipelineStatus, string> = { running: "Running", waiting: "Waiting for you", stopped: "Stopped", failed: "Failed", done: "Done" };

export default function TrainingPage() {
  const { studio, project, error, reload } = useStudio();
  const { data } = useBenchmark();
  useEffect(() => void reload(), [reload]);
  const [all, setAll] = useState(false);
  if (!studio || !project) return <Page title="Training">{!error && <Loading />}</Page>;
  const runs = studio.pipelines;
  if (runs.length === 0) return <Page title="Training"><Empty title="No run yet" action={<ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>}>{beforeTraining(project)}</Empty></Page>;
  const test = project.tests.find((entry) => entry.id === project.main_test)!;
  const open = openRun(studio) ?? (runs[0]!.status === "done" ? undefined : runs[0]);
  const said = open && nowOf(open, studio, data);
  const last = runs[0]!;
  const isOpen = (run: PipelineSummary) => Number(run.status === "running" || run.status === "waiting");
  const listed = runs.toSorted((a, b) => isOpen(b) - isOpen(a));
  const useful = listed.filter((run) => run.status !== "done" || run.score !== null);
  const unscored = useful.length > 0 ? listed.length - useful.length : 0;
  const scoreOf = (run: PipelineSummary) => (run.score === null ? "–" : percent(run.score));
  return (
    <Page title="Training" actions={said ? <><ButtonLink href="/new/">Train a new version</ButtonLink><ButtonLink kind="main" href={said.action.href}>Open the run</ButtonLink></> : <ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>}>
      {said ? <Answer title={said.title}>{said.text}</Answer> : <Answer title={`The last run is finished${last.score === null ? "" : `, with ${percent(last.score)} on the ${test.name.toLowerCase()}`}`}>Started {day(last.created_at)}.</Answer>}
      <Table label="Runs" pick tall top least={840} columns={[{ label: "Started" }, { label: "Model", width: 200 }, { label: "Method", width: 136 }, { label: "Versions", width: 112 }, { label: "State", width: 160 }, { label: test.name, width: 112, end: true }]}>
        {(all || unscored === 0 ? listed : useful).map((run) => (
          <Row key={run.id}>
            <PickCell href={`/run/?id=${run.id}`}>{day(run.created_at)}</PickCell>
            <Cell tone="quiet">{modelName(studio?.models, run.model)}</Cell>
            <Cell tone="quiet">{METHOD_NAMES[run.method]}</Cell>
            <Cell tone="quiet">{plural(run.loop, "version")}</Cell>
            <Cell tone={run.status === "waiting" ? undefined : "quiet"}>{run.status === "waiting" && <Turning />}{STATES[run.status]}</Cell>
            <Cell end num>{scoreOf(run)}</Cell>
          </Row>
        ))}
      </Table>
      {unscored > 0 && <More aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Hide the runs without a score" : `Show ${plural(unscored, "run")} without a score`}</More>}
    </Page>
  );
}
