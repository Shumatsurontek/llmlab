"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useState } from "react";
import { EmptyStack, Seen } from "@/components/activations";
import { Answer, Button, ButtonLink, Empty, Loading, Notice, Picker, PlainField } from "@/components/kit";
import { InsideViews, ModelPlaces } from "@/components/model-places";
import { Page } from "@/components/page";
import { type Activations, type ActivationsOf, drawnFrom, headlineOf, OWN_STOP } from "@/lib/activations";
import { messageOf, post } from "@/lib/api";
import { memory, minutes, plural, upper } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Version } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const POLL_MS = 1_000;
const ANOTHER = "another";

type Ask = { busy: boolean; error: string; measure: (message: string) => Promise<boolean>; stop: () => Promise<void> };
const costOf = ({ seconds, memory_gb, measured }: ActivationsOf["estimates"]["typed"]) =>
  `${measured ? "It takes" : "It should take"} about ${minutes(seconds)} and ${Math.ceil(memory_gb)} GB of memory on this Mac, and it's free.${measured ? "" : " That is an estimate, because this model was never measured here."}`;

/** What is happening now, over a page that already shows something. */
function Progress({ found, ask }: { found: ActivationsOf; ask: Ask }) {
  const { status, asked, reason } = found;
  const what = asked.length === 1 ? `"${asked[0]}"` : plural(asked.length, "message");
  if (status === "waiting") return <Notice tone="waits" action={<Button disabled={ask.busy} onClick={() => void ask.stop()}>Cancel</Button>}>{`Reading ${what} starts when the Mac is free.`}</Notice>;
  if (status === "running") return <Notice tone="waits" action={<Button disabled={ask.busy} onClick={() => void ask.stop()}>Stop</Button>}>{`Reading ${what} with both models, about ${minutes(found.estimates[asked.length === 1 ? "typed" : "suggested"].seconds)} in all.`}</Notice>;
  return status === "stopped" && reason !== OWN_STOP ? <Notice tone="quiet">{`The last measure stopped. ${reason}`}</Notice> : null;
}

/** A message of the person's own, read on this Mac when they ask. */
function Another({ found, ask, onAsked }: { found: ActivationsOf; ask: Ask; onAsked: () => void }) {
  const [text, setText] = useState("");
  const moving = found.status === "waiting" || found.status === "running";
  const own = text.trim();
  const send = async () => { if (await ask.measure(own)) { setText(""); onAsked(); } };
  return (
    <form className="another" onSubmit={(event) => { event.preventDefault(); if (own && !moving && !ask.busy) void send(); }}>
      <PlainField aria-label="Your message" placeholder="Write a message" value={text} maxLength={found.most_chars} autoFocus onChange={(event) => setText(event.target.value)} />
      <Button type="submit" kind="main" disabled={!own || moving || ask.busy}>Read it</Button>
      {found.suggested.length > 0 && <Button disabled={moving || ask.busy} onClick={() => void ask.measure("")}>{`Read ${plural(found.suggested.length, "suggested message")}`}</Button>}
      <p className="quiet">{found.cannot || `${costOf(found.estimates.typed)} Your message stays on this Mac. The last ${found.typed_kept} are kept.`}</p>
    </form>
  );
}

function Measured({ found, version, ask }: { found: ActivationsOf; version: Version; ask: Ask }) {
  const newest = found.messages.at(-1)!;
  const address = useSearchParams();
  const longest = found.messages.filter((entry) => !entry.typed).reduce((most, entry) => (entry.pieces > most.pieces ? entry : most), found.messages[0]!);
  const [picked, setPicked] = useState(address.get("message") ?? longest.id);
  const [writing, setWriting] = useState(false);
  const [awaited, setAwaited] = useState(false);
  useEffect(() => {
    if (awaited && found.status === "done") { setPicked(newest.id); setWriting(false); }
    if (awaited && (found.status === "done" || found.status === "stopped")) setAwaited(false);
  }, [awaited, found.status, newest.id]);
  const chosen = found.messages.find((entry) => entry.id === picked) ?? longest;
  useEffect(() => window.history.replaceState(null, "", `?version=${found.version}&message=${chosen.id}`), [found.version, chosen.id]);
  const { data, error } = useLoaded<Activations>(`/pipelines/${version.pipeline_id}/loops/${version.loop}/activations/${chosen.id}`);
  const message = useMemo(() => (data ? drawnFrom(data) : null), [data]);
  const views = <InsideViews open="activations" version={found.version} />;
  const picker = <Picker label="Message" value={writing ? ANOTHER : chosen.id} onChange={(value) => { setWriting(value === ANOTHER); if (value !== ANOTHER) setPicked(value); }} options={[...found.messages.map(({ id, question }) => ({ value: id, label: question })), { value: ANOTHER, label: "Write a message..." }]} />;
  if (!message) return error ? <Notice tone="error">{error}</Notice> : <Loading />;
  const { title, proof } = headlineOf(message, found.version);
  return (
    <>
      <Progress found={found} ask={ask} />
      <Answer title={title} action={views}>{proof}</Answer>
      <Seen key={message.id} message={message} blocks={found.blocks!} width={found.width!} version={found.version} picker={picker} below={writing && <Another found={found} ask={ask} onAsked={() => setAwaited(true)} />} />
      {found.cost && <p className="quiet small">{`The last measure on this Mac read ${plural(found.cost.messages, "message")} in ${minutes(found.cost.seconds)}, with ${memory(found.cost.memory_gb)} of memory.`}</p>}
    </>
  );
}

function Before({ found, ask }: { found: ActivationsOf; ask: Ask }) {
  const name = `version ${found.version}`;
  const { status, cannot, reason, suggested, estimates } = found;
  const measure = (text: string) => <Button kind="main" disabled={ask.busy} onClick={() => void ask.measure("")}>{text}</Button>;
  const stop = (text: string) => <Button disabled={ask.busy} onClick={() => void ask.stop()}>{text}</Button>;
  const first = { title: `${upper(name)} isn't measured yet`, text: `See where its activations differ from the original's, on ${plural(suggested.length, "message")} kept aside from the training. ${costOf(estimates.suggested)}`, action: measure(`Measure ${name}`) };
  const says: Record<ActivationsOf["status"], { title: string; text: string; action: React.ReactNode }> = {
    none: first,
    done: first,
    waiting: { title: "The measure starts when the Mac is free", text: "Trainings and scores go first. You can leave this page.", action: stop("Cancel") },
    running: { title: `Measuring ${name}`, text: `About ${minutes(estimates.suggested.seconds)} in all. You can leave this page.`, action: stop("Stop measuring") },
    stopped: { title: "The measure stopped", text: reason, action: measure("Try again") },
  };
  const { title, text, action } = cannot ? { title: `${upper(name)} can't be measured`, text: cannot, action: undefined } : says[status];
  return (
    <>
      <Answer title={title} action={<>{action}<InsideViews open="activations" version={found.version} /></>}>{text}</Answer>
      {found.blocks && status === "running" && <EmptyStack blocks={found.blocks} />}
    </>
  );
}

function Looked({ versions, version }: { versions: Version[]; version: Version }) {
  const router = useRouter();
  const path = `/pipelines/${version.pipeline_id}/loops/${version.loop}/activations`;
  const { data, error, reload } = useLoaded<ActivationsOf>(path);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const moving = data?.status === "waiting" || data?.status === "running";
  useEffect(() => {
    if (!moving) return;
    const timer = window.setInterval(() => void reload(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [moving, reload]);
  const send = async (to: string, body: object) => {
    setProblem("");
    setBusy(true);
    const refused = await post(to, body).then(() => "", messageOf);
    setProblem(refused);
    await reload();
    setBusy(false);
    return !refused;
  };
  const ask: Ask = { busy, error: problem, measure: (message) => send(path, { message }), stop: async () => void (await send(`${path}/stop`, {})) };
  const picker = <Picker label="Version" value={String(version.version)} onChange={(value) => router.replace(`/models/inside/activations/?version=${value}`, { scroll: false })} options={versions.map((entry) => ({ value: String(entry.version), label: `Version ${entry.version}` }))} />;
  return (
    <Page title="Models" tabs={<ModelPlaces open="inside" version={version.version} />} actions={picker}>
      {(error || problem) && <Notice tone="error">{error || problem}</Notice>}
      {!data ? !error && <Loading /> : data.messages.length > 0 ? <Measured key={version.train_job} found={data} version={version} ask={ask} /> : <Before key={version.train_job} found={data} ask={ask} />}
    </Page>
  );
}

function FromQuery() {
  const asked = Number(useSearchParams().get("version"));
  const project = useStudio().project?.id;
  const { data, error } = useLoaded<{ models: Version[] }>(project ? `/projects/${project}/models` : "");
  if (!data) return <Page title="Models">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  const first = data.models.find((entry) => entry.weights_here) ?? data.models[0];
  if (!first) return <Page title="Models"><Empty title="No model yet" action={<ButtonLink kind="main" href="/training/">Go to training</ButtonLink>}>Once you train a version, you can see here what goes through its blocks.</Empty></Page>;
  return <Looked versions={data.models} version={data.models.find((entry) => entry.version === asked) ?? first} />;
}

export default function ActivationsPage() {
  return <Suspense><FromQuery /></Suspense>;
}
