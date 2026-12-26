"use client";

import { Answer, Cell, Note, Notice, OutLink, PickCell, Row, Table } from "@/components/kit";
import { StepPage } from "@/components/page";
import { useCase } from "@/lib/use-case";
import type { StepProps } from "@/components/steps";
import { eventsOf, Logs } from "@/components/steps/events";
import { duration, percent, plural } from "@/lib/format";
import type { Benchmark, Metrics, Variant } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";
import { unfinished } from "@/lib/verdict";

const ofRange = (share: number) => percent(share).replace("%", "");
type Scores = { tests: Record<string, Record<Variant, string>>; validation: { metrics: Metrics; answers: unknown[] } };

export function ScoreStep({ step, run }: StepProps) {
  const scores = step.status === "done" ? (step.outputs as unknown as Scores) : null;
  const { data, error } = useLoaded<Benchmark>(scores ? `/projects/${run.pipeline!.project}/benchmark` : "");
  const phase = eventsOf(run.events, step.loop, "score", "phase").at(-1)?.payload.name;
  const { scoredBy } = useCase();
  const onTests = run.pipeline!.config.score_tests;
  const line = data?.lines.find((entry) => entry.pipeline_id === run.pipeline!.id && entry.loop === step.loop);
  return (
    <StepPage>
      {error && <Notice tone="error">{error}</Notice>}
      {!scores && <Answer title={unfinished(step.status, "Scoring", phase)}>{run.pipeline!.config.score_tests ? "The original and the trained model answer the same tests on this Mac." : "The trained model answers the messages kept aside, on this Mac."} A second model then guesses each meaning from the answer alone.</Answer>}
      {scores && data && line && (
        <>
          <Answer title={onTests ? `${line.label} is scored on ${plural(data.tests.length, "test")}` : `${line.label} gets ${percent(scores.validation.metrics[data.main_metric] ?? 0)} on the messages kept aside`}>{scoredBy(data.judge)}, in {duration(step.seconds)}. {data.rule}</Answer>
          {onTests && <Table label="Scores of this version" pick top least={560} columns={[{ label: "Test" }, { label: "Score", width: 88, end: true }, { label: "95% range", width: 128, end: true }, { label: "Messages", width: 112, end: true }]}>
            {data.tests.map((test) => {
              const found = line.tests[test.id];
              return found && <Row key={test.id}><PickCell href={`/evaluate/?key=${found.key}`} note={test.id === data.main_test ? "the one that decides" : undefined}>{test.name}</PickCell><Cell end num strong>{percent(found.metrics[data.main_metric]!)}</Cell><Cell end num>{percent(found.low)}–{percent(found.high)}</Cell><Cell end num>{test.questions}</Cell></Row>;
            })}
          </Table>}
          <Note>On the {scores.validation.answers.length} messages kept aside: {percent(scores.validation.metrics[data.main_metric] ?? 0)}{line.aside && `, likely ${ofRange(line.aside.low)} to ${percent(line.aside.high)}`}. They come from the same batch as the training examples, so they are easier than a test. {onTests ? <>Claude reads those answers, never the tests. <OutLink href="/benchmark/">See the benchmark</OutLink></> : <>This version has not seen the tests. <OutLink href="/benchmark/?view=versions&on=aside">Compare it with the others</OutLink></>}</Note>
        </>
      )}
      <Logs events={run.events} loop={step.loop} step="score" />
    </StepPage>
  );
}
