"use client";

import { Fragment, useMemo, useState } from "react";
import { Answer, Axis, Bar, ButtonLink, Cell, ExampleCells, Fold, Loading, More, Note, Notice, Progress, Row, Section, Switch, Table, WholeExample } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { eventsOf, Logs } from "@/components/steps/events";
import { CheckLine } from "@/components/steps/score";
import { amountsOf, KINDS, leftOf, type Learned, rowsOf, stoppedEarly } from "@/lib/mistakes";
import { count, duration, ended, minutes, plural } from "@/lib/format";
import type { DataRow, StepName } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";
import { unfinished } from "@/lib/verdict";

const PAGE = 50;
type Corrected = { games: number; won: number; corrected: number; kinds: Record<string, number> };

function PlayStep({ step, run }: StepProps) {
  const { version } = run.pipeline!.config.mistakes!;
  const progress = eventsOf(run.events, step.loop, "write", "progress");
  const played = progress.at(-1)?.payload, left = leftOf(progress);
  const phase = eventsOf(run.events, step.loop, "write", "phase").at(-1)?.payload.name;
  const games = Number(step.outputs.games ?? step.inputs.games ?? 0);
  return (
    <StepPage>
      {step.status === "done"
        ? <Answer title={`Version ${version} won ${count(Number(step.outputs.won))} of ${count(games)} new games`}>It played on this Mac in {duration(Number(step.outputs.play_seconds))}, for free. None of these games trained it, and none comes back in the comparison.</Answer>
        : <Answer title={step.status === "running" ? `Version ${version} plays ${games > 0 ? `${count(games)} ` : ""}new games` : unfinished(step.status, "Playing new games", phase)}>{played ? `${count(played.done)} of ${count(played.total)} played${played.won === undefined ? "" : `, ${count(played.won)} won so far`}.${step.status === "running" && left !== null ? ` About ${minutes(left)} left.` : ""}` : `${ended(phase ?? "On this Mac, for free")}`} Each finished game is kept if you stop.</Answer>}
      {step.status === "running" && <Progress label="Games played" done={played ? played.done / played.total : 0} />}
      <Logs events={run.events} loop={step.loop} step="write" />
    </StepPage>
  );
}

function CorrectStep({ step, run }: StepProps) {
  const { config, reason } = run.pipeline!;
  const { version } = config.mistakes!;
  const found = step.status === "done" ? (step.outputs as unknown as Corrected) : null;
  if (!found) return <StepPage><Answer title={unfinished(step.status, "Correcting its mistakes", undefined)}>Code replays each game, finds where it went wrong, and writes the right calls from there. No model is asked.</Answer></StepPage>;
  const stopped = stoppedEarly(run.pipeline!) && reason;
  const kinds = Object.entries(found.kinds).sort((a, b) => b[1] - a[1]);
  return (
    <StepPage actions={stopped && <ButtonLink kind="main" href={`/models/?version=${version}`}>Back to version {version}</ButtonLink>}>
      {stopped
        ? <Answer title="Stopped before any training">{ended(reason)} Nothing was paid.</Answer>
        : <Answer title={`${count(found.corrected)} of its games have a mistake that code can correct`}>Won or lost, each one keeps what version {version} did up to its mistake, then shows the right calls. No model wrote them.</Answer>}
      {kinds.length > 0 && (
        <Section title="The mistakes">
          <Table label="The mistakes" least={0} columns={[{ label: "What went wrong" }, { label: "Games", width: 112, end: true }]}>
            {kinds.map(([kind, games]) => <Row key={kind}><Cell wrap>{KINDS[kind] ?? kind}</Cell><Cell end num>{count(games)}</Cell></Row>)}
          </Table>
        </Section>
      )}
    </StepPage>
  );
}

const SHOWN = [{ value: "corrected", label: "Corrected" }, { value: "perfect", label: "Perfect" }, { value: "aside", label: "Kept aside" }];
const groupOf = (row: DataRow) => (row.validation ? "aside" : row.mistake ? "corrected" : "perfect");

function GatheredStep({ step, run }: StepProps) {
  const { project, config } = run.pipeline!;
  const made = step.status === "done" ? (step.outputs as { version: number; train: number; validation: number; corrected: number; perfect: number }) : null;
  const { data, error } = useLoaded<{ rows: DataRow[] }>(made ? `/projects/${project}/data/${made.version}` : "");
  const [group, setGroup] = useState("corrected");
  const [limit, setLimit] = useState(PAGE);
  const [whole, setWhole] = useState<number | null>(null);
  const rows = useMemo(() => (data?.rows ?? []).filter((row) => groupOf(row) === group), [data, group]);
  const pick = (next: string) => { setGroup(next); setLimit(PAGE); setWhole(null); };
  if (!made) return <StepPage><Answer title={unfinished(step.status, "Gathering the examples", undefined)}>The corrected games, and a share of perfect ones.</Answer></StepPage>;
  return (
    <StepPage>
      {error && <Notice tone="error">{error}</Notice>}
      <Answer title={`${count(made.train)} games to learn from, ${count(made.validation)} kept aside`}>{count(made.corrected)} corrected and {count(made.perfect)} perfect, so that version {config.mistakes!.version} also keeps what it does well. Code wrote them all.</Answer>
      {!data && !error ? <Loading /> : (
        <section className="section" aria-label="Games to learn from">
          <Bar><Switch label="Games" value={group} onChange={pick} options={SHOWN} /></Bar>
          <Table label="Games" columns={[{ label: "What it reads" }, { label: "First right call", width: "38%" }, { label: group === "corrected" ? "Mistake" : "Type", width: 208 }]}>
            {rows.slice(0, limit).map((row, index) => (
              <Fragment key={index}>
                <Row open={whole === index}>
                  <ExampleCells onOpen={() => setWhole(whole === index ? null : index)} history={row.history} learned={row.learned} speaker={row.speaker} answer={row.answer}>{row.question}</ExampleCells>
                  <Cell tone="quiet">{row.mistake ? KINDS[row.mistake] ?? row.mistake : row.topic}</Cell>
                </Row>
                {whole === index && <tr className="whole"><td colSpan={3}><WholeExample history={row.history} learned={row.learned} speaker={row.speaker} answer={row.answer}>{row.question}</WholeExample></td></tr>}
              </Fragment>
            ))}
          </Table>
          {rows.length > limit && <More onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, rows.length - limit)} more of {count(rows.length)}</More>}
        </section>
      )}
    </StepPage>
  );
}

const ONE_MEASURE = "Learning from mistakes was measured on this game only, with one training. Another one can give less, or nothing.";

function LearnedStep({ step, run }: StepProps) {
  const last = eventsOf(run.events, step.loop, "compare", "progress").at(-1), now = eventsOf(run.events, step.loop, "compare", "phase").at(-1);
  const progress = last && (!now || last.seq > now.seq) ? last.payload : undefined;
  if (step.status !== "done") {
    return (
      <StepPage>
        <Answer title={step.status === "running" ? "Both versions play the same games" : unfinished(step.status, "The comparison", undefined)}>{now && ended(`${now.payload.name}${progress ? `, ${count(progress.done)} of ${count(progress.total)}` : ""}`)} Neither version learned from them.</Answer>
        {step.status === "running" && <Progress label="Games of the comparison" done={progress ? progress.done / progress.total : 0} />}
        <Logs events={run.events} loop={step.loop} step="compare" />
      </StepPage>
    );
  }
  const told = step.outputs.mistakes as Learned;
  const { before, after } = told.sides;
  const amounts = amountsOf(told);
  return (
    <StepPage actions={<ButtonLink kind="main" href={`/models/?version=${after.version}`}>Open version {after.version}</ButtonLink>}>
      <Answer title={ended(told.said).slice(0, -1)}>{told.gap.certain ? "" : "The gap could be chance. "}{ONE_MEASURE}</Answer>
      <Section title="">
        <Table label={`What version ${after.version} gained and lost against version ${before.version}`} look="score" least={760} columns={[{ label: "Benchmark", width: 188 }, { label: <Axis />, name: "Scores from 0 to 100" }, { label: `Version ${before.version}`, width: 120, end: true }, { label: `Version ${after.version}`, width: 96, end: true }, { label: "Change", width: 120, end: true }, { label: <span className="means">What it means</span>, name: "What it means", width: 196 }]}>
          {rowsOf(told).map((row) => <CheckLine key={row.id} row={row} version={after.version} named={false} />)}
        </Table>
        <p className="note key-line"><span data-key="original">Version {before.version}</span><span data-key="own">Version {after.version}</span><span>Bars show the likely range.</span></p>
        {told.unmeasured.map((name) => <Note key={name}>{name} could not be compared: one of the two versions never took it.</Note>)}
      </Section>
      <Section title="Inside the games">
        <Table label="Inside the games" least={0} columns={[{ label: "" }, { label: `Version ${before.version}`, width: 132, narrow: 96, end: true }, { label: `Version ${after.version}`, width: 132, narrow: 96, end: true }]}>
          {amounts.map(({ name, sides }) => <Row key={name}><Cell wrap>{name}</Cell><Cell end num tone="quiet">{sides[0]}</Cell><Cell end num>{sides[1]}</Cell></Row>)}
        </Table>
      </Section>
      <Fold title="How they were compared">
        <Note>Both versions play the same {plural(told.games, "game")} on this Mac. None of them was learned or corrected. The rules of the game decide who wins, and a game that isn&apos;t finished is lost.</Note>
        <Note>Corrections that start after a game had ended are left out, unlike in the study, and that point was not measured.</Note>
      </Fold>
      <Logs events={run.events} loop={step.loop} step="compare" />
    </StepPage>
  );
}

/** The steps of a run that learns from mistakes, where they differ from the usual ones. */
export const MISTAKE_VIEWS: Partial<Record<StepName, React.ComponentType<StepProps>>> = { write: PlayStep, check: CorrectStep, approve: GatheredStep, compare: LearnedStep };
export const MISTAKE_TITLES: Partial<Record<StepName, string>> = { write: "Play new games", check: "Correct the mistakes", approve: "Games to learn from", compare: "Before and after" };
