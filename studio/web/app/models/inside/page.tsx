"use client";

import { Check, X } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { colourOf, KindsKey, labelOf, type Spot, Stack } from "@/components/depth";
import { Answer, Button, ButtonLink, Cell, Emojis, Empty, Fold, Loading, MessageCell, More, Notice, Picker, Row, Section, Switch, Table } from "@/components/kit";
import { InsideViews, ModelPlaces } from "@/components/model-places";
import { Page } from "@/components/page";
import { LooksBack } from "@/components/writes";
import { messageOf, post } from "@/lib/api";
import { hasWords } from "@/lib/emoji";
import { minutes, upper } from "@/lib/format";
import { groupsOf, isMeasured, limitsOf, looksIn, type Measured, rangeOf, resultOf, worseThanBoth } from "@/lib/inside";
import { useStudio } from "@/lib/studio-context";
import type { Inside, InsideMark, InsidePlace, Side, Version } from "@/lib/types";
import { useCase } from "@/lib/use-case";
import { useLoaded } from "@/lib/use-loaded";

const OPENS_ON = 7;
const POLL_MS = 1_000;

function Mark({ mark }: { mark: InsideMark }) {
  if (!mark) return null;
  if (mark.right === null) return <span className="other-form">{mark.note}</span>;
  const Sign = mark.right ? Check : X;
  return <Sign className="verdict-mark" data-right={mark.right} size={14} strokeWidth={2.4} role="img" aria-label={mark.right ? "Right, as agreed" : "Wrong"} />;
}

function Said({ answer }: { answer: InsidePlace["answers"][number] }) {
  const { short } = useCase();
  const text = answer.text.replace(/\s+/g, " ");
  return <div className="reply"><span className={!text ? "quiet" : !short ? undefined : hasWords(text) ? "soft" : "emoji"}>{text ? <Emojis text={text} /> : "Empty answer"}</span><Mark mark={answer.mark} /></div>;
}

function Answers({ found, spot, place }: { found: Measured; spot: Spot; place: InsidePlace }) {
  const [before, after] = [found.lines.first[0]!, found.lines.first.at(-1)!];
  return (
    <Table label="Real answers" answers least={760} columns={[{ label: "Message kept aside" }, { label: "Original", width: "24%" }, { label: labelOf(spot, found.blocks.kinds.length), width: "21%", now: true }, { label: `Version ${found.version}`, width: "19%" }]}>
      {found.shown.map((message, index) => (
        <Row key={message.question}>
          <MessageCell history={message.history} speaker={message.speaker}>{message.question}</MessageCell>
          {[before, place, after].map((column, side) => <Cell key={side} now={side === 1} tip={column.answers[index]!.text}><Said answer={column.answers[index]!} /></Cell>)}
        </Row>
      ))}
    </Table>
  );
}

function Result({ found }: { found: Measured }) {
  const total = found.blocks.kinds.length;
  const groups = groupsOf(found);
  const [spot, setSpot] = useState<Spot>({ side: "first", blocks: Math.min(OPENS_ON, total) });
  const [chosen, setChosen] = useState(groups[0]!.id);
  const [others, setOthers] = useState(false);
  const group = groups.find((entry) => entry.id === chosen)!;
  const place = found.lines[spot.side].find((entry) => entry.blocks === spot.blocks)!;
  const { title, proof } = resultOf(found);
  const jump = (blocks: number, text: string) => <button type="button" className="set" aria-pressed={spot.blocks === blocks} onClick={() => setSpot({ side: "first", blocks })}>{text}</button>;
  return (
    <>
      <Answer title={title} action={<InsideViews open="blocks" version={found.version} />}>{proof && <>{proof.lead}{jump(0, "the original")}{proof.before}{jump(total, `version ${found.version}`)}{proof.after}{proof.rest}</>}</Answer>
      <section className="depth" aria-label="Which blocks keep their training">
        <div className="depth-bar">
          <span className="quiet">Keep the training in</span>
          <Switch label="Keep the training in" value={spot.side} onChange={(side) => setSpot({ side: side as Side, blocks: spot.blocks })} options={[{ value: "first", label: "the first blocks" }, { value: "last", label: "the last blocks" }]} />
          <Switch id="groups" label="What to look at" value={chosen} onChange={setChosen} options={groups.map(({ id, name }) => ({ value: id, label: name }))} />
        </div>
        <dl className="at" aria-live="polite">
          {looksIn(group, place).map((look) => {
            const score = place.scores[look.name]!;
            return <div key={look.name} style={{ "--curve": colourOf(look) } as React.CSSProperties}><dt><i /><span>{look.title}</span></dt><dd><b>{score[0]}<small> of {score[1]}</small></b><span className="num">Likely {rangeOf(score)}</span></dd></div>;
          })}
        </dl>
        <div>
          <Stack blocks={found.blocks} line={{ found, group, spot, others, onMove: setSpot }} />
          <div className="under">
            <KindsKey blocks={found.blocks} title="Each block looks back at" />
            {found.twins.length > 0 && <More aria-pressed={others} onClick={() => setOthers(!others)}>{others ? "Hide the other trainings" : found.twins.length === 1 ? "Show the training with another seed" : `Show ${found.twins.length} trainings with other seeds`}</More>}
          </div>
          <p className="quiet" id="worse" role="status">{worseThanBoth(found, group, place) && "This mix does worse than both the original and the full version. It says nothing about what its blocks know."}</p>
        </div>
      </section>
      <Section title=""><Answers found={found} spot={spot} place={place} /></Section>
      <LooksBack shown={found.shown} blocks={found.blocks} />
      <Fold title="What this shows, and what it doesn't"><div className="limits">{limitsOf(found).map((line) => <p key={line}>{line}</p>)}</div></Fold>
    </>
  );
}

/** Before every point is measured: what it takes, how far it is, or why it can't be done. */
function Before({ found, version, reload }: { found: Inside; version: Version; reload: () => Promise<void> }) {
  const [error, setError] = useState("");
  const [asking, setAsking] = useState(false);
  const { status, points_done: done, points_total: total, estimate, blocks } = found;
  const name = `version ${found.version}`;
  const send = async (path: string) => {
    setError("");
    setAsking(true);
    try {
      await post(`/pipelines/${version.pipeline_id}/loops/${version.loop}/inside${path}`);
    } catch (problem) {
      setError(messageOf(problem));
    }
    await reload();
    setAsking(false);
  };
  const [time, space] = [minutes(estimate.seconds), Math.ceil(estimate.memory_gb)];
  const started = done > 0 && total !== null;
  const cost = estimate.measured ? `It takes about ${time} and ${space} GB of memory on this Mac, and it's free.` : `It should take about ${time} and ${space} GB of memory on this Mac. That is an estimate, because this model was never measured here. It's free.`;
  const left = found.seconds_left === null ? "It loads the model first." : found.seconds_left < 60 ? "Less than a minute left on this Mac." : `About ${minutes(found.seconds_left)} left on this Mac.`;
  const measure = (text: string) => <Button kind="main" disabled={asking} onClick={() => void send("")}>{text}</Button>;
  const says: Record<Exclude<Inside["status"], "done">, { title: string; text: string; action: React.ReactNode }> = {
    none: { title: `${upper(name)} isn't measured yet`, text: `See how its answers change when the training is kept in more or fewer blocks. ${cost}`, action: measure(`Measure ${name}`) },
    waiting: { title: "The measure starts when the Mac is free", text: "Trainings and scores go first. You can leave this page.", action: <Button disabled={asking} onClick={() => void send("/stop")}>Cancel</Button> },
    running: { title: started ? `Measuring ${name}, ${done} of ${total}` : `Measuring ${name}`, text: `${left} You can leave this page.`, action: <Button disabled={asking} onClick={() => void send("/stop")}>Stop measuring</Button> },
    stopped: { title: started ? `The measure stopped at ${done} of ${total}` : "The measure stopped before its first point", text: `${found.reason}${started ? " What was measured is kept." : ""}`, action: measure(started ? `Measure the last ${total - done}` : `Measure ${name}`) },
  };
  const { title, text, action } = found.cannot ? { title: `${upper(name)} can't be measured`, text: found.cannot, action: undefined } : says[status === "done" ? "none" : status];
  const share = started && !found.cannot ? Math.round((done / total) * 100) : null;
  return (
    <>
      {error && <Notice tone="error">{error}</Notice>}
      <Answer title={title} action={<>{action}<InsideViews open="blocks" version={found.version} /></>}>{text}</Answer>
      {share !== null && <div className="track" role="progressbar" aria-label="Measured" aria-valuenow={share} aria-valuemin={0} aria-valuemax={100}><i style={{ width: `${share}%` }} /></div>}
      {blocks && (
        <>
          <section className="depth" data-before="true" aria-label="The blocks of the model"><div><Stack blocks={blocks} /><div className="under"><KindsKey blocks={blocks} title={`${found.model}, ${blocks.kinds.length} blocks. Each looks back at`} /></div></div></section>
          <LooksBack shown={found.shown} blocks={blocks} />
        </>
      )}
    </>
  );
}

function Looked({ versions, version }: { versions: Version[]; version: Version }) {
  const router = useRouter();
  const { data, error, reload } = useLoaded<Inside>(`/pipelines/${version.pipeline_id}/loops/${version.loop}/inside`);
  const moving = data?.status === "waiting" || data?.status === "running";
  useEffect(() => {
    if (!moving) return;
    const timer = window.setInterval(() => void reload(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [moving, reload]);
  const picker = <Picker label="Version" value={String(version.version)} onChange={(value) => router.replace(`/models/inside/?version=${value}`, { scroll: false })} options={versions.map((entry) => ({ value: String(entry.version), label: `Version ${entry.version}` }))} />;
  return (
    <Page title="Models" tabs={<ModelPlaces open="inside" version={version.version} />} actions={picker}>
      {error && <Notice tone="error">{error}</Notice>}
      {!data ? !error && <Loading /> : isMeasured(data) ? <Result key={version.train_job} found={data} /> : <Before key={version.train_job} found={data} version={version} reload={reload} />}
    </Page>
  );
}

function FromQuery() {
  const asked = Number(useSearchParams().get("version"));
  const project = useStudio().project?.id;
  const { data, error } = useLoaded<{ models: Version[] }>(project ? `/projects/${project}/models` : "");
  if (!data) return <Page title="Models">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  const first = data.models.find((entry) => entry.weights_here) ?? data.models[0];
  if (!first) return <Page title="Models"><Empty title="No model yet" action={<ButtonLink kind="main" href="/training/">Go to training</ButtonLink>}>Once you train a version, you can see here what the training changed inside it.</Empty></Page>;
  return <Looked versions={data.models} version={data.models.find((entry) => entry.version === asked) ?? first} />;
}

export default function InsidePage() {
  return <Suspense><FromQuery /></Suspense>;
}
