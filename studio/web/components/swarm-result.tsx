"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Answer, Button, ButtonLink, Cell, Defined, Emojis, Fold, Note, Notice, Row, Table } from "@/components/kit";
import { LeftChart } from "@/components/left-chart";
import { ModelPlaces } from "@/components/model-places";
import { Page } from "@/components/page";
import { Animal } from "@/components/squirrel";
import { messageOf, post } from "@/lib/api";
import { percent, plural } from "@/lib/format";
import { ANIMALS, inProgress, isEmoji, signOf, topOf, writingNow } from "@/lib/swarm";
import type { Swarm } from "@/lib/types";

const POLL_MS = 1_000;

function Thread({ swarm, shown, only, last }: { swarm: Swarm; shown: number; only: number | null; last: boolean }) {
  const turns = swarm.threads[shown] ?? [];
  const next = last ? writingNow(swarm) : null;
  const speaker = (seat: number) => <span className="speaker"><Animal name={ANIMALS[seat]!} size={24} /><span>{swarm.seats[seat]!.label}</span></span>;
  const asideOf = (seat: number) => (only === null ? undefined : seat !== only);
  return (
    <ol className="speech" aria-label={`Thread ${shown + 1}`}>
      {turns.map((turn) => {
        const sign = signOf(turn, swarm.unit);
        return (
          <li key={turn.turn} data-aside={asideOf(turn.seat)} data-round={(turn.turn > 0 && turn.turn % swarm.seats.length === 0) || undefined}>
            {speaker(turn.seat)}
            <span className={isEmoji(turn.text) ? "message-of emoji" : "message-of"}>{turn.text.trim() ? <Emojis text={turn.text} /> : <span className="quiet">No answer</span>}</span>
            <span className="mark-of">{sign && <span className={sign.wrong ? "lost" : undefined}>{sign.text}</span>}</span>
          </li>
        );
      })}
      {next !== null && <li data-aside={asideOf(next)}>{speaker(next)}<span className="quiet">Writing</span><span /></li>}
    </ol>
  );
}

export function SwarmResult({ swarm, reload }: { swarm: Swarm; reload: () => Promise<void> }) {
  const router = useRouter();
  const live = inProgress(swarm);
  const known = swarm.threads.length;
  const [asked, setAsked] = useState<number | null>(null);
  const [only, setOnly] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!live) return;
    const timer = window.setInterval(() => void reload(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [live, reload]);
  useEffect(() => { if (!live) setBusy(false); }, [live]);
  const each = swarm.settings.rounds * swarm.seats.length;
  const now = Math.min(swarm.settings.times - 1, Math.floor(swarm.said / each));
  const shown = asked ?? (live ? now : 0);
  const act = async (does: () => Promise<void>) => {
    setError("");
    setBusy(true);
    try {
      await does();
    } catch (problem) {
      setError(messageOf(problem));
      setBusy(false);
    }
  };
  const stop = () => act(async () => { await post(`/swarms/${swarm.id}/stop`); await reload(); });
  const again = () => act(async () => {
    const { id } = await post<{ id: string }>(`/projects/${swarm.project}/swarms`, { subject: swarm.subject, models: swarm.seats.map((seat) => seat.id), ...swarm.settings });
    router.replace(`/models/swarm/?id=${id}`);
  });
  const [title, line] = topOf(swarm);
  const emoji = swarm.unit === "emoji";
  const actions = live ? <Button disabled={busy} onClick={() => void stop()}>{busy ? "Stopping" : "Stop"}</Button> : (
    <>
      {swarm.status === "stopped" && <Button disabled={busy} onClick={() => void again()}>Try again</Button>}
      <ButtonLink kind="main" href="/models/swarm/">New swarm</ButtonLink>
    </>
  );
  return (
    <Page title="Models" tabs={<ModelPlaces open="swarm" />} actions={actions}>
      {error && <Notice tone="error">{error}</Notice>}
      <Answer title={title}>{line}</Answer>
      <div className="swarm">
        <section>
          <header className="section-head">
            <h2>{swarm.subject}</h2>
            <nav className="numbers" aria-label="Threads">
              <span className="quiet" aria-hidden>Thread</span>
              {Array.from({ length: swarm.settings.times }, (_, index) => <button key={index} type="button" className="plain num" disabled={index >= known && !(live && index === now)} aria-current={index === shown} aria-label={`Thread ${index + 1}`} onClick={() => setAsked(live && index === now ? null : index)}>{index + 1}</button>)}
            </nav>
          </header>
          <p className="cast" aria-hidden>{swarm.seats.map((seat, index) => <span key={seat.id}><Animal name={ANIMALS[index]!} size={20} />{seat.label}</span>)}</p>
          <Thread swarm={swarm} shown={shown} only={only} last={live && shown === now} />
        </section>
        <section>
          <header className="section-head"><h2>What is left of the first round</h2></header>
          <Note>{emoji ? "Counts emoji, not words or meaning: how many of a model's emoji someone already used in round 1." : "Counts words, not meaning: how many of a model's words someone already used in round 1."}</Note>
          <LeftChart facts={swarm.facts} rounds={swarm.settings.rounds} only={only} />
          <Table label="How each model behaves" least={0} columns={[{ label: "Model" }, { label: "Rule kept", width: 84, end: true }, { label: "Repeats", width: 84, end: true }, { label: "Left", width: 60, end: true }]}>
            {swarm.facts.map((fact, seat) => (
              <Row key={swarm.seats[seat]!.id}>
                <Cell tip={swarm.seats[seat]!.name}><button type="button" className="who-button" aria-pressed={only === seat} onClick={() => setOnly(only === seat ? null : seat)}><Animal name={ANIMALS[seat]!} size={20} />{fact.label}</button></Cell>
                <Cell end num>{fact.messages ? `${fact.kept} of ${fact.messages}` : "–"}</Cell>
                <Cell end num>{fact.later ? `${fact.repeats} of ${fact.later}` : "–"}</Cell>
                <Cell end num>{fact.left.length ? percent(fact.left.at(-1)!) : "–"}</Cell>
              </Row>
            ))}
          </Table>
          {known > 0 && <Note>Counted by code on {plural(known, "thread")} of one subject. Another subject can change all of it.</Note>}
          <Fold title="How this is counted">
            <Defined items={[
              ["The rule", `Every model reads the same words, the ones of “Prompt only” in Benchmark: “${swarm.rule.trim()}”`],
              ["Rule kept", `${emoji ? "The message is only emoji." : "The message has the form that this use case checks."} An empty or cut message breaks the rule.`],
              ["Repeats", "At least 80% the same as one of its own earlier messages."],
              ["Left", `The last point of the chart. Low means that the model moved on to other ${swarm.unit}. It says nothing about sense.`],
            ]} />
          </Fold>
        </section>
      </div>
    </Page>
  );
}
