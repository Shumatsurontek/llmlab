"use client";

import { useEffect, useRef, useState } from "react";
import { Axis, Button, Cell, Group, Note, Notice, OutLink, Paragraph, Plot, Row, Section, Table } from "@/components/kit";
import { promptOf, Recipe } from "@/components/benchmark";
import { count, lasts, percent } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Baseline, Model, Project, PromptCheck } from "@/lib/types";
import { usePrompts } from "@/lib/use-prompts";
import { soFar } from "@/lib/verdict";
import { alreadySaid, cutsOf, filledSaid, leftSaid, speedSaid, testSaid, timeSaid } from "@/lib/worth";

const PLACE = "prompts";

const asideOf = ({ cut, filled, before_rule: before }: NonNullable<PromptCheck["result"]>["lines"][number]) =>
  [cut && `${count(cut.count)} cut`, filled && `${count(filled)} ran on`, before !== undefined && `${percent(before)} before the rule`].filter(Boolean).join(", ");

/** Before a first training: the original and its prompts, on messages kept aside, free. Once the test has scored them, one line says what they and the last version got. */
export function PromptsFirst({ project, model, row, paid = false }: { project: Project; model: Model; row?: boolean; paid?: boolean }) {
  const { off } = useStudio();
  const { benchmark, check, error, failed, busy, scored, act } = usePrompts(project.id, model.id);
  const place = useRef<HTMLDivElement>(null);
  const [opened, setOpened] = useState(false);
  const ready = check !== null;
  useEffect(() => { if (ready && window.location.hash === `#${PLACE}`) place.current?.scrollIntoView({ block: "center" }); }, [ready]);
  if (paid && check && !check.result && !opened) setOpened(true);
  if (benchmark && scored) {
    const said = soFar(benchmark, model.id, promptOf(benchmark, model.id));
    return row && said ? <Group title="So far" changed={false} value={said.closed}><Paragraph>{said.open}</Paragraph><Note><OutLink href="/benchmark/">See the scores and the best prompt</OutLink></Note></Group> : null;
  }
  if (!benchmark) return null;
  if (!check) return error ? <Notice tone="error">{error}</Notice> : null;
  const { result, estimate } = check;
  const top = result?.lines.find((line) => line.name === result.best);
  const time = lasts(estimate);
  const first = check.to_make && `First, ${check.to_make.download_gb > 0 ? `it downloads the original model (${check.to_make.download_gb.toFixed(1)} GB) and converts it into` : "it converts the original model into"} a file of about ${check.to_make.file_gb.toFixed(1)} GB, once. It stays on this Mac.`;
  const inside = (
    <>
      <Paragraph>{result ? [alreadySaid(result), testSaid(result, check.test), speedSaid(result), cutsOf(result)].filter(Boolean).join(" ") : `A good prompt can be enough. This tries ${model.name} without training, on ${count(check.messages)} messages.`}{check.left_out && ` ${check.left_out}`}</Paragraph>
      {result && (
        <Table label="Before training" least={0} columns={[{ label: "Set-up" }, { label: <Axis />, name: "Score with its range", width: "40%" }, { label: "Right", width: 72, end: true }]}>
          {result.lines.map((line) => <Row key={line.name} selected={line === top}><Cell wrap>{line.label}<small> {asideOf(line)}</small></Cell><Cell><Plot tight value={line.score} low={line.low} high={line.high} best={top!.score} /></Cell><Cell end num>{percent(line.score)}</Cell></Row>)}
        </Table>
      )}
      {first && !busy && <Paragraph>{first}</Paragraph>}
      {(failed || (check.status === "stopped" && check.reason)) && <Notice tone="error">{failed || check.reason}</Notice>}
      <div className="buttons end">
        {busy ? <Button onClick={() => void act("/stop")}>Stop</Button> : (!result || check.old || check.status === "stopped") && <Button disabled={off || check.cannot !== ""} onClick={() => void act("")}>{result ? "Measure again" : "Measure the prompts first"}</Button>}
        <span className="quiet" role="status">{busy ? (check.status === "waiting" && !check.phase ? "Waiting for this Mac" : check.phase || "Starting") : check.cannot || (result && !check.old ? "" : `${check.old ? "The examples changed since. " : ""}Free, on this Mac. ${timeSaid(estimate, model.name)}`)}</span>
      </div>
      {(check.correction || check.form) && <Note>{[check.correction, check.form].filter(Boolean).join(" ")}</Note>}
      {result && <Note>{filledSaid(result.lines, result.messages)} {count(result.messages)} messages, kept aside from training.{check.simulated && " Simulated: these scores are made up."}</Note>}
      {result && result.best !== "original" && <Recipe data={benchmark} kind={result.best as Baseline} name="this prompt" open={result.room === "little"} />}
    </>
  );
  return (
    <div id={PLACE} ref={place}>
      {row ? <Group title="Without training" changed={false} open={opened} value={busy ? `Measuring now, ${leftSaid(check)}` : top ? `The best prompt gets ${percent(top.score)} right` : `Not measured yet. Free, ${time}`}>{inside}</Group> : <Section title={result ? result.title : "Is training worth it?"}>{inside}</Section>}
    </div>
  );
}
