"use client";

import { useCallback, useEffect, useState } from "react";
import { ChecksTable } from "@/components/checks";
import { Answer, Axis, Button, Cell, Fold, Loading, More, Note, Notice, OutLink, PickCell, PlainButton, Row, Section, Switch, Table } from "@/components/kit";
import { StepPage } from "@/components/page";
import { useCase } from "@/lib/use-case";
import type { StepProps } from "@/components/steps";
import { eventsOf, Logs } from "@/components/steps/events";
import { get, messageOf, post } from "@/lib/api";
import { useStudio } from "@/lib/studio-context";
import { count, duration, minutes, percent, plural, sideBySide, signed } from "@/lib/format";
import type { Benchmark, CheckAnswers, CheckRow, CheckTable, Metrics, Variant } from "@/lib/types";
import { asideHref } from "@/lib/setups";
import { useLoaded } from "@/lib/use-loaded";
import { unfinished } from "@/lib/verdict";

const ofRange = (share: number) => percent(share).replace("%", "");
type Scores = { tests: Record<string, Record<Variant, string>>; validation: { metrics: Metrics; answers: unknown[] } };
const POLL_MS = 2000;
const PAGE = 20;
const WORKING = ["waiting", "running"];

const HALF_DOT = 7;
function Side({ side, own }: { side: CheckRow["before"]; own: boolean }) {
  const at = (share: number) => `${(share * 100).toFixed(1)}%`;
  return <div className="plot" data-own={own}><i style={{ left: `min(${at(side.low)}, ${at(side.score)} - ${HALF_DOT}px)`, right: `min(${at(1 - side.high)}, ${at(1 - side.score)} - ${HALF_DOT}px)` }} /><b style={{ left: at(side.score) }} /></div>;
}

const Named = ({ name, tone, strong, children }: { name: string; tone?: "quiet"; strong?: boolean; children: React.ReactNode }) => <td className={["end num", tone, strong && "strong"].filter(Boolean).join(" ")} data-name={name}>{children}</td>;

export function CheckLine({ row, version, onRead, named = true }: { row: CheckRow; version: number; onRead?: (id: string) => void; named?: boolean }) {
  const shown = sideBySide(row.before.score, row.after.score, row.gap.gain);
  const readable = row.general && !(row.once && row.id === GENERAL);
  return (
    <Row>
      <PickCell href={row.key ? `/evaluate/?key=${row.key}` : undefined} onPick={readable && onRead ? () => onRead(row.id) : undefined}>{row.name}<small>{count(row.questions)} {row.asked}{row.decides && ", decides"}{row.detail && ", a detail"}{row.studied > 0 && `, ${count(row.studied)} left out`}{row.once && ", each asked once"}</small></PickCell>
      <td><div className="pair" role="img" aria-label={`${row.against} ${shown.before}, version ${version} ${shown.after}`} data-guess={row.guessing > 0 || undefined}><Side side={row.before} own={false} /><Side side={row.after} own /></div></td>
      <Named name="Compared with" tone="quiet">{shown.before}{named && <small>{row.against}</small>}</Named>
      <Named name={`Version ${version}`} strong>{shown.after}</Named>
      <Named name="Change">{shown.gap}<small>{signed(row.gap.low)} to {signed(row.gap.high)}</small></Named>
      <td className="means" data-tone={row.meaning.tone}>{row.meaning.word}{row.meaning.more && <small>{row.meaning.more}</small>}</td>
    </Row>
  );
}
const GENERAL = "arc-easy";

const KINDS = [{ value: "changed", label: "Changed" }, { value: "all", label: "All" }];
/** Both answers to each question. The ones that changed come first, since they make the score. */
function Reading({ path, name, version, onClose }: { path: string; name: string; version: number; onClose: () => void }) {
  const { data, error } = useLoaded<CheckAnswers>(`${path}/${name}`);
  const [kind, setKind] = useState("changed");
  const [most, setMost] = useState(PAGE);
  if (error) return <Notice tone="error">{error}</Notice>;
  if (!data) return <Loading />;
  const rows = data.rows.filter((row) => !row.studied && (kind === "all" || row.before.share !== row.after.share));
  const said = (side: CheckAnswers["rows"][number]["before"]) => <Cell wrap tip={side.answer} tone={side.share ? undefined : "quiet"}><div className="clamped">{side.given ? `${side.why || "Always right"}. ` : side.share ? "Right. " : "Wrong. "}{side.given ? `Chose ${side.given.join(", ")}` : side.answer || "Empty answer"}</div></Cell>;
  return (
    <Section title={`${data.name}, question by question`} aside={<><Switch label="Which questions" value={kind} onChange={(next) => { setKind(next); setMost(PAGE); }} options={KINDS} /><PlainButton onClick={onClose}>Close</PlainButton></>}>
      <Table label={`Answers on ${data.name}`} least={860} columns={[{ label: "Question" }, { label: "Right answer", width: 176 }, { label: "Original", width: 224 }, { label: `Version ${version}`, width: 224 }]}>
        {rows.slice(0, most).map((row) => (
          <Row key={row.question}>
            <Cell wrap tip={row.question}><div className="clamped">{row.question}</div></Cell>
            <Cell tone="quiet" wrap>{row.options.length > 0 ? `${row.right}. ${row.options["ABCD".indexOf(row.right)] ?? ""}` : row.right || "Follows every rule"}</Cell>
            {said(row.before)}{said(row.after)}
          </Row>
        ))}
        {rows.length === 0 && <tr><td className="none" colSpan={4}>Every question got the same score from both.</td></tr>}
      </Table>
      {rows.length > most && <More onClick={() => setMost(most + PAGE)}>Show {count(Math.min(PAGE, rows.length - most))} more</More>}
    </Section>
  );
}

/** Every benchmark of this version. The table follows a job that measures more of them. */
function Checks({ path, title }: { path: string; title?: string }) {
  const [data, setData] = useState<CheckTable | null>(null);
  const [error, setError] = useState("");
  const [wanted, setWanted] = useState<string[]>([]);
  const [read, setRead] = useState("");
  const load = useCallback(async () => {
    try {
      setData(await get<CheckTable>(path));
      setError("");
    } catch (problem) {
      setError(messageOf(problem));
    }
  }, [path]);
  const working = WORKING.includes(data?.job?.status ?? "");
  useEffect(() => { void load(); }, [load]);
  useEffect(() => {
    if (!working) return;
    const timer = window.setInterval(() => void load(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [working, load]);
  const act = async (address: string, body: object) => {
    try {
      await post(address, body);
      setWanted([]);
    } catch (problem) {
      setError(messageOf(problem));
      return;
    }
    await load();
  };
  if (!data) return error ? <Notice tone="error">{error}</Notice> : <Loading />;
  const { job, version } = data;
  const taken = new Set(data.rows.filter((row) => !row.once).map((row) => row.id));
  const missing = (job?.status === "done" ? [] : (job?.asked ?? [])).filter((id) => !taken.has(id));
  const shown = working ? data.rows.filter((row) => !missing.includes(row.id)) : data.rows;
  const left = data.left.filter((check) => !missing.includes(check.id));
  const guesses = data.rows.some((row) => row.guessing > 0);
  const share = job && job.total > 0 ? job.done / job.total : 0;
  return (
    <>
      <Answer title={title ?? data.title}>{data.line}</Answer>
      {error && <Notice tone="error">{error}</Notice>}
      <Section title="">
        <Table label={`Benchmarks, what each is compared with, and version ${version}`} look="score" least={760} columns={[{ label: "Benchmark", width: 188 }, { label: <Axis />, name: "Scores from 0 to 100" }, { label: "Compared with", width: 120, end: true }, { label: `Version ${version}`, width: 96, end: true }, { label: "Change", width: 120, end: true }, { label: <span className="means">What it means</span>, name: "What it means", width: 196 }]}>
          {shown.map((row) => <CheckLine key={row.id} row={row} version={version} onRead={setRead} />)}
          {missing.map((id, index) => (
            <tr key={id}>
              <td>{[...data.left, ...data.rows].find((check) => check.id === id)?.name ?? id}</td>
              <td colSpan={4} aria-live="polite">{!working ? <span className="lost">{job!.reason || "Nothing was scored."}</span> : index > 0 || job!.status === "waiting" ? <span className="quiet">Waiting for its turn</span> : <><span className="num">{job!.phase || "Starting"}{job!.total > 0 && `, ${count(job!.done)} of ${count(job!.total)}`}</span><div className="track"><i style={{ width: `${share * 100}%` }} /></div></>}</td>
              <td className="means">{!working ? <PlainButton onClick={() => void act(path, { wanted: missing })}>Try again</PlainButton> : index === 0 && <PlainButton onClick={() => void act(`${path}/stop`, {})}>Stop</PlainButton>}</td>
            </tr>
          ))}
        </Table>
        <p className="note key-line"><span data-key="original">What it is compared with</span><span data-key="own">Version {version}</span>{guesses && <span data-key="guess">Guessing, 25%</span>}<span>Bars show the likely range.</span></p>
        {data.general_checks > 1 && <Note>With {data.general_checks} benchmarks outside the use case, one can look real by luck, so each needs a clearer gap to count.</Note>}
        {data.copied && <Note>{data.copied}</Note>}
        {data.rows.filter((row) => row.caution).map((row) => <Note key={row.id}>{row.detail ? row.caution : `${row.name}: ${row.caution}`}</Note>)}
        {data.again && !working && <Note>{data.again.said}</Note>}
        {data.again && !working && missing.length === 0 && (data.cannot ? <Note>{data.cannot}</Note> : <Button onClick={() => void act(path, { wanted: data.again!.wanted })}>Measure again, free, about {minutes(data.again.seconds)}</Button>)}
      </Section>
      {read && <Reading key={read} path={path} name={read} version={version} onClose={() => setRead("")} />}
      {left.length > 0 && !working && (
        <Fold title="Run more benchmarks">
          {data.cannot ? <Note>{data.cannot}</Note> : (
            <>
              <ChecksTable offered={left} instead={data.instead} value={wanted} onChange={setWanted} />
              <Note>{data.note}</Note>
              <Button disabled={wanted.length === 0} onClick={() => void act(path, { wanted })}>{wanted.length === 0 ? "Run the benchmarks" : `Run ${plural(wanted.length, "benchmark")}, free`}</Button>
            </>
          )}
        </Fold>
      )}
    </>
  );
}

export function ScoreStep({ step, run }: StepProps) {
  const scores = step.status === "done" ? (step.outputs as unknown as Scores) : null;
  const stays = useStudio().project?.stays_here ?? true;
  const { data, error } = useLoaded<Benchmark>(scores ? `/projects/${run.pipeline!.project}/benchmark` : "");
  const phase = eventsOf(run.events, step.loop, "score", "phase").at(-1)?.payload.name;
  const { scoredBy } = useCase();
  const onTests = run.pipeline!.config.score_tests;
  const line = data?.lines.find((entry) => entry.pipeline_id === run.pipeline!.id && entry.loop === step.loop);
  return (
    <StepPage>
      {error && <Notice tone="error">{error}</Notice>}
      {!scores && <Answer title={unfinished(step.status, "Scoring", phase)}>{onTests ? "The original and the trained model answer the same tests on this Mac." : "The trained model answers the messages kept aside, on this Mac."}</Answer>}
      {scores && !data && !error && <Loading />}
      {scores && data && line && (
        <>
          <Checks path={`/pipelines/${run.pipeline!.id}/loops/${step.loop}/checks`} title={onTests ? undefined : `${line.label} gets ${percent(scores.validation.metrics[data.main_metric] ?? 0)} on the messages kept aside`} />
          {!onTests && <Note>This version has not seen the tests. <OutLink href={asideHref(line.data_version)}>Compare it with the others</OutLink></Note>}
          <Fold title="How it was scored">
          <Note>{scoredBy(data.judge)}, in {duration(step.seconds)}. {data.rule}</Note>
          <Note>On the {scores.validation.answers.length} messages kept aside: {percent(scores.validation.metrics[data.main_metric] ?? 0)}{line.aside && `, likely ${ofRange(line.aside.low)} to ${percent(line.aside.high)}`}. They come from the same batch as the training examples, so they are easier than a test. {onTests && <>{stays ? "These answers stay on this Mac: Claude gets counts and averages only." : "Claude reads those answers, never the tests."} <OutLink href="/benchmark/">See the benchmark</OutLink></>}</Note>
          </Fold>
        </>
      )}
      <Logs events={run.events} loop={step.loop} step="score" />
    </StepPage>
  );
}
