"use client";

import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import { Answer, Aside, BoxCell, Button, Cell, Choice, Group, Groups, Note, Notice, PickCell, PlainButton, Row, Section, Settings, Table } from "@/components/kit";
import { ModelPlaces } from "@/components/model-places";
import { Page } from "@/components/page";
import { Animal } from "@/components/squirrel";
import { messageOf, post } from "@/lib/api";
import { date, percent, plural, size } from "@/lib/format";
import { aboutTime, ANIMALS, secondsOf, threadOf } from "@/lib/swarm";
import type { SwarmSettings, SwarmStart } from "@/lib/types";

const ORDER = { same: "The same each round", mixed: "Mixed each round" };
const AS_TESTED = 0.1;
const FEWEST = 2;

export function StartSwarm({ project, version, start }: { project: string; version?: number; start: SwarmStart }) {
  const router = useRouter();
  const [subject, setSubject] = useState(start.subject);
  const [chosen, setChosen] = useState(start.suggested);
  const [settings, setSettings] = useState(start.usual);
  const [error, setError] = useState("");
  const [asking, setAsking] = useState(false);
  const thread = useRef<HTMLDivElement>(null);
  const change = (one: Partial<SwarmSettings>) => setSettings((known) => ({ ...known, ...one }));
  const changed = (Object.keys(start.usual) as (keyof SwarmSettings)[]).some((key) => settings[key] !== start.usual[key]);
  const enough = chosen.length >= FEWEST;
  const messages = chosen.length * settings.rounds;
  const putBack = () => { setSettings(start.usual); thread.current?.querySelector("summary")?.focus(); };
  const begin = async () => {
    setError("");
    setAsking(true);
    try {
      const { id } = await post<{ id: string }>(`/projects/${project}/swarms`, { subject, models: chosen, ...settings });
      router.push(`/models/swarm/?id=${id}`);
    } catch (problem) {
      setError(messageOf(problem));
      setAsking(false);
    }
  };
  const numbers = (values: number[]) => values.map((value) => ({ value: String(value), label: String(value) }));
  return (
    <Page title="Models" tabs={<ModelPlaces open="swarm" version={version} />} actions={<Button kind="main" disabled={!enough || !subject.trim() || asking} onClick={() => void begin()}>{asking ? "Starting" : "Start the swarm"}</Button>}>
      {error && <Notice tone="error">{error}</Notice>}
      <Answer title="Let your models talk to each other">
        {enough ? `They answer in turn, and each one reads all that came before. ${messages} messages, ${plural(settings.times, "time")}. Free on this Mac, about ${aboutTime(secondsOf(start, chosen.length, settings))}.` : `Choose at least ${FEWEST} models.`}
      </Answer>
      <Section title="What they talk about">
        <textarea className="field subject" rows={2} aria-label="What they talk about" maxLength={start.most_chars} value={subject} onChange={(event) => setSubject(event.target.value)} />
      </Section>
      <Section title="Who talks" aside={<Aside>{chosen.length >= start.most_models ? `${start.most_models} is the most` : `${chosen.length} of ${start.most_models}`}</Aside>}>
        <Table label="Models" look="checks who" least={0} columns={[{ label: "Model", width: 300 }, { label: "Made from" }, { label: start.test, width: 120, end: true }, { label: "File", width: 96, end: true }]}>
          {start.models.map((model) => {
            const place = chosen.indexOf(model.id);
            return (
              <Row key={model.id}>
                <BoxCell checked={place >= 0} disabled={place < 0 && chosen.length >= start.most_models} onChange={(on) => setChosen((known) => (on ? [...known, model.id] : known.filter((id) => id !== model.id)))}>
                  <span className="seat">{place >= 0 && <Animal name={ANIMALS[place]!} size={20} />}</span>{model.label}
                </BoxCell>
                <Cell tone="quiet">{model.made_from}</Cell>
                <Cell end num>{model.score === null ? "–" : percent(model.score)}</Cell>
                <Cell end num>{model.bytes === null ? "–" : size(model.bytes)}</Cell>
              </Row>
            );
          })}
        </Table>
        <Note>Every model is told the same rule, in the words of “Prompt only” in Benchmark. Keep an original in the thread: it shows what training changed.</Note>
      </Section>
      <Section title="Settings" aside={changed ? <PlainButton onClick={putBack}>Back to the usual values</PlainButton> : <Aside>All on the usual values</Aside>}>
        <div ref={thread}>
          <Groups>
            <Group title="The thread" changed={changed} value={threadOf(settings)}>
              <Settings>
                <Choice label="Rounds" help="Each model speaks once in each round." value={String(settings.rounds)} options={numbers(start.choices.rounds)} onChange={(value) => change({ rounds: Number(value) })} />
                <Choice label="Order" help="Who speaks first weighs on the others." value={settings.order} options={start.choices.order.map((value) => ({ value, label: ORDER[value] }))} onChange={(value) => change({ order: value as SwarmSettings["order"] })} />
                <Choice label="Freedom" help="Higher gives more varied answers." value={String(settings.freedom)} options={start.choices.freedom.map((value) => ({ value: String(value), label: value === AS_TESTED ? `${value}, as in the tests` : String(value) }))} onChange={(value) => change({ freedom: Number(value) })} />
                <Choice label="Times" help="The same subject again. One thread can be luck." value={String(settings.times)} options={numbers(start.choices.times)} onChange={(value) => change({ times: Number(value) })} />
              </Settings>
            </Group>
          </Groups>
        </div>
      </Section>
      {start.earlier.length > 0 && (
        <Section title="Earlier swarms">
          <Table label="Earlier swarms" look="past" least={560} columns={[{ label: "Subject" }, { label: "Models", width: 160 }, { label: "Threads", width: 112, end: true }, { label: "Made", width: 96, end: true }]}>
            {start.earlier.map((swarm) => (
              <Row key={swarm.id}>
                <PickCell href={`/models/swarm/?id=${swarm.id}`} note={swarm.status === "done" ? undefined : swarm.status === "stopped" ? "Stopped" : "In progress"}>{swarm.subject}</PickCell>
                <Cell tip={swarm.models.join(", ")} always><span className="animals" role="img" aria-label={swarm.models.join(", ")}>{swarm.models.map((name, seat) => <Animal key={name} name={ANIMALS[seat]!} size={20} />)}</span></Cell>
                <Cell end num>{swarm.times}</Cell>
                <Cell end num>{date(swarm.created_at)}</Cell>
              </Row>
            ))}
          </Table>
        </Section>
      )}
    </Page>
  );
}
