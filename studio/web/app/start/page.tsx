"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { Exchange, isReady, isTaken, Opening, Parts, SentenceBox, TestReading, Words } from "@/components/drafts";
import { Button, ButtonLink, Confirm, Notice } from "@/components/kit";
import { Messages, Page } from "@/components/page";
import { Examples, Starts, WithClaude } from "@/components/starts";
import { messageOf, post, remove } from "@/lib/api";
import { hrefOf, useDraft } from "@/lib/drafts";
import { day } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { DraftEntry } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const FORM = "words";

function Drafts() {
  const { data } = useLoaded<{ drafts: DraftEntry[] }>("/drafts");
  if (!data || data.drafts.length === 0) return null;
  return (
    <div className="earlier">
      <h3>Drafts</h3>
      {data.drafts.map((draft) => <Link key={draft.id} href={hrefOf(draft.id)}><span>{draft.name || draft.sentence}</span><span className="quiet">{draft.job || draft.state === "proposing" ? "Claude is working" : day(draft.created_at)}</span></Link>)}
    </div>
  );
}

const Start = ({ words, goal }: { words: string; goal: string }) => <><Messages /><Starts words={words} goal={goal}><Drafts /><Examples /></Starts></>;
const Sentence = ({ sentence }: { sentence: string }) => <div className="talk"><Messages /><WithClaude sentence={sentence}><Drafts /></WithClaude></div>;

function OneDraft({ id, part }: { id: string; part: string }) {
  const desk = useDraft(id);
  const router = useRouter();
  const { studio, reload, choose } = useStudio();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState("");
  const { draft, error } = desk;
  if (!draft) return <Page title="New use case"><Opening error={error} /></Page>;
  const drop = async () => {
    try {
      await remove(`/drafts/${id}`);
      router.push("/start/");
    } catch (problem) {
      setFailed(messageOf(problem));
    }
  };
  const away = <Confirm title="Delete this draft?" action="Delete" keep="Keep it" danger onConfirm={() => void drop()} trigger={<Button disabled={desk.busy}>Delete</Button>}>The proposal and the messages written for it are deleted. What Claude already used stays counted.</Confirm>;
  if (draft.state === "made") return <Page title="New use case"><Notice tone="quiet" action={<Button kind="main" onClick={() => { choose(draft.project); router.push("/data/"); }}>Open it</Button>}>This draft is a use case now.</Notice></Page>;
  if (draft.state !== "open") {
    return (
      <div className="talk">
        <div className="head"><h1 tabIndex={-1}>New use case</h1>{away}</div>
        <Messages />
        {failed && <Notice tone="error">{failed}</Notice>}
        <div className="thread"><Exchange key={draft.state} desk={desk} /></div>
        {draft.state !== "proposing" && <SentenceBox again={id} start={draft.state === "proposed" || draft.state === "free" ? "" : draft.sentence} label="Say it another way" button="Ask again" note={draft.state === "proposed" && studio?.writer === "claude" ? "Your sentence goes to Anthropic. A new proposal replaces this one" : undefined} />}
      </div>
    );
  }
  const ready = isReady(draft, studio !== null && isTaken(draft, studio.projects));
  const create = async () => {
    setBusy(true);
    setFailed("");
    try {
      const { project } = await post<{ project: string }>(`/drafts/${id}/use-case`);
      await reload();
      choose(project);
      router.push("/data/");
    } catch (problem) {
      setFailed(messageOf(problem));
      setBusy(false);
    }
  };
  const back = () => router.push(hrefOf(id));
  const cancel = <ButtonLink href={hrefOf(id)}>Back</ButtonLink>;
  const read = async () => { if (await desk.act("test/read")) back(); };
  const notices = (failed || error) && <Notice tone="error">{failed || error}</Notice>;
  if (part === "goal") return <Page named title={draft.proposal!.name} notices={notices} actions={<>{cancel}<Button kind="main" type="submit" form={FORM}>Save</Button></>}><Words desk={desk} formId={FORM} onSaved={back} /></Page>;
  if (part === "test") return <Page named title={draft.proposal!.name} notices={notices} actions={<>{cancel}<Button kind="main" disabled={draft.test.length === 0 || draft.test_read || draft.test.some((row) => !row.answer)} onClick={() => void read()}>{draft.test_read ? "Read" : "I read them all"}</Button></>}><TestReading desk={desk} /></Page>;
  return (
    <Page named title={draft.proposal!.name} notices={notices} actions={<>{away}<Button kind={ready ? "main" : undefined} disabled={busy || !ready} onClick={() => void create()}>{busy ? "Creating…" : "Create this use case"}</Button></>}>
      <Parts desk={desk} />
    </Page>
  );
}

function FromQuery() {
  const query = useSearchParams();
  const id = query.get("draft");
  const sentence = query.get("sentence") ?? "";
  if (id) return <OneDraft key={id} id={id} part={query.get("part") ?? ""} />;
  return sentence || query.get("with") === "claude" ? <Sentence sentence={sentence} /> : <Start words={query.get("words") ?? ""} goal={query.get("goal") ?? ""} />;
}

export default function StartPage() {
  return <Suspense><FromQuery /></Suspense>;
}
