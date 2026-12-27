"use client";

import { Check } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Answer, Aside, Axis, Button, ButtonLink, Cell, Confirm, Fold, Loading, Note, Notice, Paragraph, PlainButton, Plot, RadioCell, Reply, Row, Section, Table } from "@/components/kit";
import { Band, Headline, Live, State } from "@/components/live";
import { Page } from "@/components/page";
import { Seat, SideChart } from "@/components/side-chart";
import { get, messageOf, post } from "@/lib/api";
import { curveOf } from "@/lib/curves";
import { count, errorOf, minutes, modelName, percent, planned, plural, upper, usd } from "@/lib/format";
import { answeredAt, flatterySaid, gapSaid, headlineOf, homeOf, inSmallWords, inWords, isAtWork, isOver, leftOf, listed, methodOf, moneyOf, priceIsReady, progressOf, reasonsOf, verdictSaid, waitsForPrice } from "@/lib/side";
import { useStudio } from "@/lib/studio-context";
import type { SideBySide, SideRun, Span } from "@/lib/types";
import { useCase } from "@/lib/use-case";

const EVERY_MS = 1500;
const LATER = "Its price comes after the others";
export type SidePart = "price" | "train" | "score";
const PARTS: [SidePart, string][] = [["price", "Price"], ["train", "Training"], ["score", "Score"]];

/** The comparison, read again while one of its versions is at work. */
function useSide(id: string) {
  const [group, setGroup] = useState<SideBySide | null>(null);
  const [error, setError] = useState("");
  const refresh = useCallback(async () => {
    try {
      setGroup(await get<SideBySide>(`/side-by-side/${id}`));
      setError("");
    } catch (problem) {
      setError(messageOf(problem));
    }
  }, [id]);
  const going = !group || group.runs.some((run) => run.status === "running");
  useEffect(() => {
    void refresh();
    if (!going) return;
    const timer = window.setInterval(() => void refresh(), EVERY_MS);
    return () => window.clearInterval(timer);
  }, [refresh, going]);
  return { group, error, refresh };
}

const Named = ({ run }: { run: SideRun }) => <>Version {run.version}<Aside>{methodOf(run)}</Aside></>;

function Parts({ id, open, at, group }: { id: string; open: SidePart; at: SidePart; group: SideBySide }) {
  const reached = PARTS.findIndex(([part]) => part === at);
  return (
    <nav className="tabs steps" aria-label="Parts of this run">
      <Link className="tab" href={`/run/?id=${group.runs[0]!.id}&loop=1&step=approve`}><Check size={14} aria-hidden />Examples</Link>
      {PARTS.map(([part, title], index) => index > reached
        ? <span key={part} className="tab" aria-disabled="true">{title}</span>
        : <Link key={part} className="tab" href={`/run/?id=${id}&loop=1&step=${part}`} aria-current={part === open ? "step" : undefined}>{(index < reached || (group.verdict && group.verdict.kind !== "none")) && <Check size={14} aria-hidden />}{title}</Link>)}
    </nav>
  );
}

/** Stops one version, or all of those at work. */
function Stop({ runs, group, plain, onDone, onProblem }: { runs: SideRun[]; group: SideBySide; plain?: boolean; onDone: () => void; onProblem: (text: string) => void }) {
  const [stopping, setStopping] = useState(false);
  const one = runs.length === 1 ? runs[0]! : null;
  const others = group.runs.filter((run) => isAtWork(run) && !runs.includes(run));
  const word = stopping ? "Stopping…" : plain ? "Stop" : `Stop ${one ? methodOf(one) : runs.length === 2 && group.runs.length === 2 ? "both" : "all"}`;
  const saved = one?.checks.at(-1)?.[0];
  const stop = async () => {
    setStopping(true);
    try {
      const answer = await post<{ gpu_off: boolean; detail: string }>(one ? `/pipelines/${one.id}/stop` : `/side-by-side/${group.id}/stop`, {});
      onProblem(answer.gpu_off ? "" : answer.detail);
    } catch (problem) {
      onProblem(messageOf(problem));
    }
    setStopping(false);
    onDone();
  };
  const training = runs.some((run) => run.training);
  return (
    <Confirm
      title={one ? `Stop ${methodOf(one)}?` : `Stop ${runs.length === 2 ? "both" : `all ${inSmallWords(runs.length)}`}?`} action={one ? "Stop" : "Stop all"} keep={training ? "Keep training" : "Keep going"} danger onConfirm={() => void stop()}
      trigger={plain ? <PlainButton disabled={stopping} aria-label={`Stop ${methodOf(one!)}`}>{word}</PlainButton> : <Button kind="danger" disabled={stopping}>{word}</Button>}
    >
      {one && others.length > 0 && `${listed(others.map(methodOf))} ${others.length > 1 ? "go" : "goes"} on. `}
      {!training ? "What is already done is kept, and you can go on later." : one ? (saved ? `You can go on from step ${count(saved)} later, after a new price.` : "Nothing is saved yet: it would start again from step 1, after a new price.") : "Each one keeps its last saved step, so you can go on later, after a new price."}
    </Confirm>
  );
}

function Answers({ runs }: { runs: SideRun[] }) {
  const { short } = useCase();
  const first = runs.find((run) => run.samples.length > 0)?.samples.at(-1);
  if (!first) return null;
  return (
    <>
      <h2>{runs.some((run) => run.training) ? "What they answer now" : "Their last answers"}</h2>
      <ol className="says">
        {first.items.slice(0, short ? undefined : 1).map(({ question }, index) => (
          <li key={question}>
            <p className="bubble">{question}</p>
            <dl className="each" data-long={!short || undefined}>
              {runs.map((run, place) => {
                const seen = run.samples.at(-1);
                return seen && (
                  <div key={run.id} data-off={isOver(run) || undefined}>
                    <dt><Seat place={place} />{[methodOf(run), answeredAt(run, seen.step)].filter(Boolean).join(", ")}</dt>
                    <dd><Reply>{seen.items[index]?.answer ?? ""}</Reply></dd>
                  </div>
                );
              })}
            </dl>
          </li>
        ))}
      </ol>
    </>
  );
}

function Training({ group, stop, onProblem }: { group: SideBySide; stop: (runs: SideRun[], plain?: boolean) => React.ReactNode; onProblem: (text: string) => void }) {
  const { studio } = useStudio();
  const { runs } = group;
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const going = runs.filter((run) => run.training);
  const over = runs.filter((run) => run.error);
  const atWork = runs.filter(isAtWork);
  const settled = going.length === 0 && over.length > 0;
  const again = async (run: SideRun) => {
    try {
      await post(`/pipelines/${run.id}/resume`);
      router.push(`/run/?id=${run.id}${run.usd > 0 ? "&loop=1&step=price" : ""}`);
    } catch (problem) {
      onProblem(messageOf(problem));
    }
  };
  const why = () => {
    setOpen(true);
    window.setTimeout(() => { const log = document.querySelector<HTMLElement>("#side-log summary"); log?.focus(); log?.scrollIntoView({ block: "center" }); });
  };
  const headline = headlineOf(runs);
  const retry = (run: SideRun) => {
    const free = run.at !== "train" && run.at !== "price";
    if (free || run.usd > 0) return <PlainButton aria-label={`${free ? "Go on" : "Try again"} with ${methodOf(run)}`} onClick={() => void again(run)}>{free ? "Go on" : "Try again"}</PlainButton>;
    return (
      <Confirm title={`Try ${methodOf(run)} again?`} action="Try again" keep="Go back" onConfirm={() => void again(run)} trigger={<PlainButton aria-label={`Try again with ${methodOf(run)}`}>Try again</PlainButton>}>
        {run.approved_usd > 0 ? `Nothing was spent on it, so the price you approved still holds: up to ${usd(run.approved_usd)}.` : "You see its price first."}
      </Confirm>
    );
  };
  const table = (
    <Table label="Versions in training" look="trio" least={0} columns={[{ label: "Version", width: "29%" }, { label: "Progress" }, { label: "Error", width: 72, end: true }, ...(going.length > 0 ? [{ label: "Left", width: 72, end: true }] : []), { label: "Cost", width: 72, end: true }, { label: "", name: "Actions", width: settled ? 80 : 64, end: true }]}>
      {runs.map((run, place) => (
        <Row key={run.id}>
          <Cell><Seat place={place} /><Named run={run} /></Cell>
          <Cell num>{priceIsReady(run) ? <Link className="link" href={`/run/?id=${run.id}&loop=1&step=price`} aria-label={`See the price of ${methodOf(run)}`}>See its price</Link> : waitsForPrice(run) ? LATER : isOver(run) && run.kept_step === null ? <span className={run.status === "failed" ? "lost" : "quiet"}>{progressOf(run)}</span> : progressOf(run)}</Cell>
          <Cell end num name="Error">{run.checks.length > 0 && errorOf(run.checks.at(-1)![1])}</Cell>
          {going.length > 0 && <Cell end num name="Left">{run.seconds_left !== null && leftOf(run.seconds_left)}</Cell>}
          <Cell end num name="Cost">{usd(run.usd)}</Cell>
          <Cell end>{(run.training || waitsForPrice(run)) && atWork.length > 1 ? stop([run], true) : settled && run.error ? !group.kept && retry(run) : run.error ? <PlainButton aria-label={`Why ${methodOf(run)} ${run.status === "failed" ? "failed" : "stopped"}`} onClick={why}>Why</PlainButton> : null}</Cell>
        </Row>
      ))}
    </Table>
  );
  const drawn = runs.some((run) => run.checks.length > 0);
  return (
    <>
      <State><Headline>{headline}</Headline><p className="num">{moneyOf(runs, studio?.trainer === "fake")}</p>{settled && reasonsOf(runs).map((reason) => <p key={reason}>{reason}</p>)}</State>
      {drawn
        ? <Live chart={<><SideChart runs={runs} label={headline} />{table}{!runs.every(isOver) && <Note>A lower error is a good sign, not a result: the scores decide.</Note>}</>} beside={<Answers runs={runs} />} />
        : <Section title="">{table}</Section>}
      {((over.length > 0 && !settled) || runs.some((run) => run.log.length > 0)) && (
        <div id="side-log">
          <Fold key={String(open)} title="Log" open={open}>
            {!settled && over.map((run) => <Paragraph key={run.id}>{methodOf(run)}: {run.error} Nothing more is spent on it.</Paragraph>)}
            {runs.filter((run) => run.log.length > 0).map((run) => <pre key={run.id} className="log" tabIndex={0}>{run.log.map((line) => `${methodOf(run)}  ${line}`).join("\n")}</pre>)}
          </Fold>
        </div>
      )}
    </>
  );
}

function AtHome({ group }: { group: SideBySide }) {
  const { project } = useStudio();
  const alive = group.runs.filter((run) => isAtWork(run) || run.status === "done");
  const now = alive.find((run) => run.status === "running") ?? null;
  return (
    <>
      <Answer title={now ? `${now.at === "score" ? "Scoring" : "Preparing"} version ${now.version}, ${alive.indexOf(now) + 1} of ${alive.length}` : "Waiting for one version"}>
        The same messages kept aside, on this Mac, one version after the other. The scores appear together, once all are done.
      </Answer>
      <Section title="">
        <Table label="Scoring" look="sums" least={0} columns={[{ label: "Version", width: "40%" }, { label: "State" }]}>
          {group.runs.map((run) => <Row key={run.id}><Cell><Named run={run} /></Cell><Cell num={run === now} tone={run === now ? undefined : "quiet"}>{run.status === "waiting" ? <Link className="link" href={`/run/?id=${run.id}&loop=1&step=price`}>See its price</Link> : homeOf(run, run === now)}</Cell></Row>)}
        </Table>
        {project?.stays_here && <Note>Nothing leaves this Mac.</Note>}
      </Section>
    </>
  );
}

function Result({ group, choice, onChoose }: { group: SideBySide; choice: string; onChoose: (id: string) => void }) {
  const verdict = group.verdict!;
  const { title, text } = verdictSaid(group, verdict);
  const compared = group.runs.filter((run) => run.scores);
  const kept = group.runs.find((run) => run.id === group.kept);
  const mine = group.runs.find((run) => run.id === choice);
  const best = Math.max(0, ...compared.map((run) => run.scores!.score));
  const questions = compared[0]?.scores?.questions ?? 0;
  const pairs = verdict.checks ?? 0;
  return (
    <>
      <Answer title={kept ? `You kept version ${kept.version}, trained with ${methodOf(kept)}` : title}>{kept && !(verdict.kind === "keep" && kept.id === verdict.pick) ? `${title}. ${text}` : text}</Answer>
      <Section title="">
        <Table label="Versions on the messages kept aside" look="keep" pick least={0} columns={[{ label: "Version", width: "22%" }, { label: "Score", width: 64, narrow: 60, end: true }, { label: <Axis />, name: "Likely range, from 0 to 100" }, { label: mine && compared.length > 1 ? `Against version ${mine.version}` : "", width: 220, narrow: 204, end: true }, { label: "Lost elsewhere", width: 136, narrow: 112, end: true }, { label: "Training", width: 80, narrow: 64, end: true }, { label: "Cost", width: 72, narrow: 56, end: true }]}>
          {group.runs.map((run) => {
            if (!run.scores) return <Row key={run.id} off><Cell><Named run={run} /></Cell><Cell span={6} tone="quiet">{run.status === "stopped" ? "Stopped" : run.at === "train" || run.at === "price" ? "Failed in training" : "Failed before its scores"}, so it isn’t compared</Cell></Row>;
            const own = run.id === choice;
            const gap = own ? undefined : verdict.gaps[run.id]?.[choice];
            return (
              <Row key={run.id} selected={own}>
                <RadioCell group="keep" value={run.id} checked={own} disabled={Boolean(group.kept) || compared.length < 2} note={methodOf(run)} onPick={() => onChoose(run.id)}>Version {run.version}</RadioCell>
                <Cell end num strong>{percent(run.scores.score)}</Cell>
                <Cell><Plot tight own={own} value={run.scores.score} low={run.scores.low} high={run.scores.high} best={best} /></Cell>
                <Cell end num tone={gap?.certain ? undefined : "quiet"} name={mine && `Against version ${mine.version}`} none={!gap}>{gap ? gapSaid(gap) : "–"}</Cell>
                <Cell end name="Lost elsewhere">{run.lost ? <span className="lost" data-tip={run.lost.fell}>{upper(run.lost.said.replace("lost points on ", ""))}</span> : <span className="quiet">No sure loss</span>}</Cell>
                <Cell end num name="Training">{minutes(run.seconds)}</Cell>
                <Cell end num name="Cost">{usd(run.usd)}</Cell>
              </Row>
            );
          })}
        </Table>
        {compared.length > 1 && <Note>{flatterySaid(verdict, compared.length)} Its fair score comes from the tests, which only the version you keep will see.</Note>}
      </Section>
      {compared.length > 1 && (
        <Fold title="How they are compared">
          <Paragraph>All answered the same {count(questions)} messages, kept aside from training. A gap is real when its range excludes zero.{pairs > 1 && ` With ${pairs} gaps to judge, each range is a little wider.`}</Paragraph>
          <Paragraph>These messages also chose the step that each version keeps, so all the scores here are a little high.</Paragraph>
          <Paragraph>Each method was trained once. This compares {inSmallWords(compared.length)} versions, not the methods: another seed could change a small gap.</Paragraph>
        </Fold>
      )}
    </>
  );
}

function Price({ group }: { group: SideBySide }) {
  const { studio } = useStudio();
  const runs = group.runs.filter((run) => run.approved_usd > 0);
  const asking = group.runs.filter(waitsForPrice);
  const sum = (key: "expected_usd" | "approved_usd") => runs.reduce((total, run) => total + run[key], 0);
  return (
    <>
      <Answer title={runs.length > 0 ? `You approved up to ${usd(sum("approved_usd"))} for ${inSmallWords(runs.length)} version${runs.length > 1 ? "s" : ""}` : "No price is approved now"}>
        {asking.length > 0 ? <>{listed(asking.map(methodOf))} {asking.length > 1 ? "wait for their" : "waits for its"} new price. {!asking.some(priceIsReady) && `${LATER}.`}{asking.filter(priceIsReady).map((run) => <Link key={run.id} className="link" href={`/run/?id=${run.id}&loop=1&step=price`}>See the price of {methodOf(run)}</Link>)}</> : "One machine for each, at the same time. Each one stops by itself before its own limit."}
      </Answer>
      {runs.length > 0 && <Section title="What was approved">
        <SumsTable rows={runs.map((run) => ({ key: run.id, version: run.version, method: run.method, seconds: run.expected_seconds, expected: run.expected_usd, most: run.approved_usd }))} machine={studio?.gpus.find((card) => card.id === group.gpu)?.name ?? "Modal"} />
      </Section>}
    </>
  );
}

type Line = { key: string; version: number; method: SideRun["method"]; seconds: number; expected: number; most: number };
/** One row for each version, then the work on this Mac and the total when the page knows it. */
export function SumsTable({ rows, machine, home, onTakeOut }: { rows: Line[]; machine: string; home?: Span; onTakeOut?: (key: string) => void }) {
  const sum = (key: "expected" | "most") => rows.reduce((total, row) => total + row[key], 0);
  const longest = Math.max(...rows.map((row) => row.seconds));
  return (
    <Table label="What will run" look="sums" least={0} columns={[{ label: "Version", width: "30%" }, { label: "Machine" }, { label: "Expected time", width: 140, narrow: 112, end: true }, { label: "Expected", width: 120, narrow: 84, end: true }, { label: "At most", width: 120, narrow: 84, end: true }, ...(onTakeOut ? [{ label: "", name: "Take out", width: 104, narrow: 84, end: true }] : [])]}>
      {rows.map((row) => (
        <Row key={row.key}>
          <Cell>Version {row.version}<Aside>{methodOf(row)}</Aside></Cell><Cell tone="quiet">{machine}</Cell><Cell end num>{minutes(row.seconds)}</Cell>
          <Cell end num name="Expected">{usd(row.expected)}</Cell><Cell end num name="At most">{usd(row.most)}</Cell>
          {onTakeOut && <Cell end><PlainButton aria-label={`Take out ${methodOf(row)}`} onClick={() => onTakeOut(row.key)}>Take out</PlainButton></Cell>}
        </Row>
      ))}
      {home !== undefined && <Row><Cell>Model files and scores</Cell><Cell tone="quiet">This Mac</Cell><Cell end num>{planned(home)}</Cell><Cell end num name="Expected">Free</Cell><Cell end num name="At most">Free</Cell>{onTakeOut && <Cell />}</Row>}
      <Row total><Cell>Total</Cell><Cell /><Cell end num>{planned({ least: longest + (home?.least ?? 0), most: longest + (home?.most ?? 0) })}</Cell><Cell end num name="Expected">{usd(sum("expected"))}</Cell><Cell end num name="At most">{usd(sum("most"))}</Cell>{onTakeOut && <Cell />}</Row>
    </Table>
  );
}

/** Several versions of one run, on one page: their price, their training, then the choice of one. */
export function SideBySidePage({ id, groupId, part }: { id: string; groupId: string; part: SidePart | null }) {
  const { group, error, refresh } = useSide(groupId);
  const { studio, off, reload } = useStudio();
  const router = useRouter();
  const [problem, setProblem] = useState("");
  const [chosen, setChosen] = useState("");
  const [busy, setBusy] = useState(false);
  const curves = useMemo(() => group?.runs.map((run) => curveOf(run.curve)) ?? [], [group]);
  const pulse = group?.runs.map((run) => run.status + run.at).join();
  useEffect(() => void reload(), [reload, pulse]);
  if (!group) return <Page title="Training">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  const { runs, verdict } = group;
  const alive = runs.filter(isAtWork);
  const training = runs.some((run) => run.training);
  const trained = runs.some((run) => run.kept_step !== null);
  const at: SidePart = training || !trained ? "train" : "score";
  const open = part && (part !== "score" || at === "score") ? part : at;
  const choice = group.kept ?? (chosen || verdict?.pick || "");
  const mine = runs.find((run) => run.id === choice);
  const left = runs.find((run) => run.id === group.left_alone);
  const act = async (path: string, next: (answer: { id: string }) => string) => {
    setBusy(true);
    setProblem("");
    try {
      const answer = await post<{ id: string }>(path, {});
      await reload();
      router.push(next(answer));
    } catch (failure) {
      setProblem(messageOf(failure));
      void refresh();
    }
    setBusy(false);
  };
  const ordinary = <Button kind="main" disabled={busy || off} onClick={() => void act(`/side-by-side/${group.id}/ordinary`, (answer) => `/run/?id=${answer.id}`)}>Keep it as an ordinary run</Button>;
  const stop = (which: SideRun[], plain?: boolean) => <Stop runs={which} group={group} plain={plain} onDone={() => void refresh()} onProblem={setProblem} />;
  const unsure = runs.filter((run) => run.gpu_unconfirmed);
  const actions = (
    <>
      {alive.length > 0 && stop(alive)}
      {open !== at && <ButtonLink href={`/run/?id=${id}`}>{at === "score" ? "See the scores" : "Follow the training"}</ButtonLink>}
      {verdict?.kind === "none" && <ButtonLink kind="main" href="/new/">Start a new run</ButtonLink>}
      {open === "score" && verdict && verdict.kind === "alone" && !group.kept && ordinary}
      {open === "score" && mine && !group.kept && verdict && verdict.kind !== "alone" && <Button kind="main" disabled={busy || off} onClick={() => void act(`/pipelines/${mine.id}/tests`, () => `/run/?id=${mine.id}`)}>Keep version {mine.version} and test it</Button>}
      {group.kept && mine && <ButtonLink kind="main" href={`/run/?id=${mine.id}`}>Open version {mine.version}</ButtonLink>}
    </>
  );
  const phase = alive.find((run) => run.phase.startsWith("Paused"))?.phase;
  const notices = (
    <>
      {error && !off && <Notice tone="error">Connection lost. The trainings continue without this page, which catches up when it is back.</Notice>}
      {left && <Notice tone="waits" action={ordinary}>Only {methodOf(left)} is left, so there is nothing to compare. Stop it, or keep it as an ordinary run.</Notice>}
      {phase && <Notice tone="waits">{phase}</Notice>}
      {unsure.length > 0 && <Notice tone="error" action={<Button disabled={busy} onClick={() => void act(`/side-by-side/${group.id}/stop`, () => `/run/?id=${id}`)}>Ask again</Button>}>Could not confirm that the machine of {listed(unsure.map(methodOf))} stopped. Its highest price stays set aside until Modal answers.</Notice>}
      {problem && <Notice tone="error">{problem}</Notice>}
    </>
  );
  const band = open === "train" && runs.some((run) => run.step > 0) && (
    <div className="bands">{runs.map((run, index) => <Band key={run.id} curve={curves[index]!} total={run.total} version={run.version} />)}</div>
  );
  return (
    <Page title="Training" whenOff="The trainings in progress continue without it." band={band} tabs={<Parts id={id} open={open} at={at} group={group} />} actions={actions} notices={notices}>
      {open === "price" ? <Price group={group} /> : open === "train" ? <Training group={group} stop={stop} onProblem={setProblem} /> : verdict ? <Result group={group} choice={choice} onChoose={setChosen} /> : <AtHome group={group} />}
      {open === "score" && !verdict && <Note>{inWords(runs.length)} versions of {modelName(studio?.models, group.model)}, {plural(runs.filter((run) => run.status === "done").length, "is", "are")} scored.</Note>}
    </Page>
  );
}
