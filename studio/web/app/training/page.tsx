"use client";

import { useEffect, useState } from "react";
import { Answer, ButtonLink, Cell, Empty, Loading, More, PickCell, Row, Table, Turning } from "@/components/kit";
import { LiveThumb, Thumb } from "@/components/painting";
import { Page } from "@/components/page";
import { beforeTraining, day, lower, METHOD_NAMES, modelName, plural } from "@/lib/format";
import { nowOf, versionOf } from "@/lib/now";
import { firstRun, rowsOf, type RunRow } from "@/lib/runs";
import { useBenchmark, useStudio } from "@/lib/studio-context";

const STATES: Record<RunRow["state"], string> = { running: "Running", waiting: "Waiting for you", choose: "Waiting for you", stopped: "Stopped", failed: "Failed", done: "" };

export default function TrainingPage() {
  const { studio, project, error, reload } = useStudio();
  const { data, error: unread } = useBenchmark();
  useEffect(() => void reload(), [reload]);
  const [all, setAll] = useState(false);
  if (!studio || !project) return <Page title="Training">{!error && <Loading />}</Page>;
  const last = firstRun(studio.pipelines);
  if (!last) return <Page title="Training"><Empty title="No run yet" action={<ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>}>{beforeTraining(project)}</Empty></Page>;
  if (!data && !unread) return <Page title="Training"><Loading /></Page>;
  const test = project.game ? "Games won" : project.tests.find((entry) => entry.id === project.main_test)!.name;
  const listed = rowsOf(studio.pipelines, data, (run) => versionOf(data, run));
  const useful = listed.filter((row) => row.state !== "done" || row.score !== null);
  const unscored = useful.length > 0 ? listed.length - useful.length : 0;
  const open = last.status !== "done" || listed.some((row) => row.id === last.id && row.state === "choose");
  const ended = listed.find((row) => row.runs.some((run) => run.id === last.id))?.said;
  const lastSaid = ended && (project.game ? `${ended} games won` : `${ended} on the ${lower(test)}`);
  const said = open && nowOf(last, studio, data);
  return (
    <Page title="Training" actions={said ? <><ButtonLink href="/new/">Train a new version</ButtonLink><ButtonLink kind="main" href={said.action.href}>Open the run</ButtonLink></> : <ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>}>
      {said ? <Answer title={said.title}>{said.text}</Answer> : <Answer title={`The last run is finished${!lastSaid ? "" : `, with ${lastSaid}`}`}>Started {day(last.created_at)}.</Answer>}
      <Table label="Runs" look="runs" pick tall top least={680} columns={[{ label: "Version" }, { label: "Model", width: 200, narrow: 156 }, { label: "Method", width: 176, narrow: 160 }, { label: "Started", width: 136, narrow: 112 }, { label: test, width: 144, narrow: 128, end: true }]}>
        {(all || unscored === 0 ? listed : useful).map((row) => {
          const [run, methods] = [row.runs[0]!, row.methods.map((method) => METHOD_NAMES[method]).join(", ")];
          return (
            <Row key={row.id}>
              <PickCell href={`/run/?id=${row.id}`} note={row.note} before={row.live ? <LiveThumb pipeline={row.live.run.id} loop={row.live.run.loop} version={row.live.version} beat={studio} /> : <Thumb version={row.made ?? {}} />}>{row.name}</PickCell>
              <Cell tone="quiet">{modelName(studio.models, run.model)}</Cell>
              <Cell tone="quiet" tip={methods}>{methods}</Cell>
              <Cell tone="quiet">{day(run.created_at)}</Cell>
              {row.state === "done" ? <Cell end num tip={row.scored === null ? undefined : `The score of version ${row.scored}`} always>{row.said || "–"}</Cell>
                : <Cell end tone={STATES[row.state] === STATES.waiting ? undefined : "quiet"}>{STATES[row.state] === STATES.waiting && <Turning />}{STATES[row.state]}</Cell>}
            </Row>
          );
        })}
      </Table>
      {unscored > 0 && <More aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Hide the runs without a score" : `Show ${plural(unscored, "run")} without a score`}</More>}
    </Page>
  );
}
