"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Closed, TO_START } from "@/components/bringing";
import { Button, ButtonLink, Notice, OutLink } from "@/components/kit";
import { READING } from "@/components/taking";
import { AnswerHills, EVENED, Evening, Rows, Told } from "@/components/teaches";
import { useNaming } from "@/components/naming";
import { Messages, Page } from "@/components/page";
import { AddFiles, useFiles } from "@/components/traces";
import { messageOf, post } from "@/lib/api";
import { count, plural } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { OwnPage, TracePlan, TraceReport } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const MOST_NAME = 60;
const LEFT_OUT: Record<string, string> = {
  close_to_test: "too close to a test message",
  same_person: "from the same people as the test",
  not_fitting: "without an answer that is short enough",
  rating: "rated bad",
  other_labels: "with a less common label",
  evened: "to even the labels",
  too_many: "over what a use case holds",
};
const lower = (text: string) => text.charAt(0).toLowerCase() + text.slice(1);
const joined = (parts: { count: number; why: string }[]) => parts.map((part) => `${count(part.count)} ${part.why}`).join(", ");
const partOf = (id: string, part: string) => `/traces/?${new URLSearchParams({ import: id, part })}`;

/** A file or conversations, on the same page as a public dataset. Its words were masked when they were read. */
export function Own({ id }: { id: string }) {
  const router = useRouter();
  const { choose } = useStudio();
  const { data, error, reload } = useLoaded<OwnPage>(`/traces/${id}/summary`);
  const [picked, setPicked] = useState("");
  const [even, setEven] = useState(false);
  const files = useFiles(id, () => void reload());
  const wrap = (children: React.ReactNode, actions?: React.ReactNode, notices?: React.ReactNode) => <div className="bringing"><Page title={data?.name ?? "Your file"} back={TO_START} actions={actions} notices={<>{files.message}{notices}</>}>{children}</Page></div>;
  if (!data) return wrap(error ? null : <Closed from="On this Mac" title="Reading it" band />, undefined, error && <Notice tone="error" action={<Button onClick={() => void reload()}>Try again</Button>}>{error}</Notice>);
  const { answer, unit, size } = data;
  const talks = unit === "conversations";
  const uneven = answer.uneven && !even;
  const take = () => router.push(`/taken/?${new URLSearchParams({ import: id, ...(even && { even: "1" }) })}`);
  return wrap(
    <>
      <Closed from={data.name} title={answer.title} line={even ? EVENED : answer.why} care={uneven || answer.keeps.length > 0 || answer.stop !== ""} />
      <AnswerHills answer={answer} even={even} seed={size} picked={picked} onPick={setPicked} />
      <div className="two">
        <Rows key={picked} answer={answer} reads="It reads" picked={picked} onEvery={() => setPicked("")} />
        <dl className="told">
          <Told name={talks ? "Conversations" : "Examples"} num>{count(size)}{!answer.single && <span>{plural(answer.counted.rows, "answer")} to learn from</span>}</Told>
          {data.languages.length > 0 && <Told name="Language">{data.languages.join(", ")}</Told>}
          <Told name="Private">It stays on this Mac<span>Claude never reads it</span></Told>
          {data.hidden.length > 0 && <Told name="Hidden">{data.hidden.map((entry) => `${count(entry.found)} ${lower(entry.label)}`).join(", ")}<span>It can miss a name. <Link className="link" href={partOf(id, "private")}>Check what is hidden</Link></span></Told>}
          {data.left_out.length > 0 && <Told name="Left out">{data.left_out.map((part) => <p key={part.why}>{count(part.count)} {part.why}</p>)}</Told>}
          {answer.watch.length > 0 && <Told name="Watch" care>{answer.watch.map((note) => <p key={note}>{note}</p>)}</Told>}
          <Told name="It answers">{answer.says}</Told>
          {answer.uneven && <Evening even={even} onEven={setEven} />}
          <Told name="Take">All {count(size)}<span>1 in 10 is kept aside, and {count(data.choices.test)} are the test</span></Told>
        </dl>
      </div>
      {data.few && <p className="ask-more">{plural(size, talks ? "conversation" : "example")} {size === 1 ? "is" : "are"} few to learn from. Add another file if you have one: Claude can&apos;t write more like these, because it would have to read yours.</p>}
    </>,
    data.project ? <Button kind="main" onClick={() => { choose(data.project); router.push("/data/"); }}>Open its use case</Button> : <>
      <AddFiles busy={files.reading} onFiles={files.add}>Add a file</AddFiles>
      <Button kind="main" disabled={data.refusal !== ""} onClick={take}>Take {plural(size, talks ? "conversation" : "example")}</Button>
    </>,
    data.refusal && data.refusal !== answer.stop && <Notice tone="quiet" action={<ButtonLink href={partOf(id, "learn")}>Choose what to learn</ButtonLink>}>{data.refusal}</Notice>,
  );
}

const SHARES = [["learn", "To learn from"], ["aside", "Kept aside, to follow the training"], ["test", "The test. It never sees these"]] as const;

/** The same page as while it was read, so that nothing moves before its hills are painted. */
const Sharing = () => <Closed title={READING} line="Setting the test aside." band />;

/** What was taken, how it is shared, and one name to give before the use case exists. */
function Ready({ page, report, even }: { page: OwnPage; report: TraceReport; even: boolean }) {
  const router = useRouter();
  const { choose, reload } = useStudio();
  const naming = useNaming(report, null);
  const [plan, setPlan] = useState<TracePlan | null>(null);
  const [failed, setFailed] = useState("");
  const [busy, setBusy] = useState(false);
  const { id } = report;
  const { choices, unit } = page;
  useEffect(() => {
    let current = true;
    post<TracePlan>(`/traces/${id}/plan`, { ...choices, system: "", even }).then((found) => current && setPlan(found)).catch((problem) => current && setFailed(messageOf(problem)));
    return () => { current = false; };
  }, [id, choices, even]);
  if (!plan) return failed ? <Notice tone="error">{failed}</Notice> : <Sharing />;
  const shares = plan.conversations;
  const all = shares.learn + shares.aside + shares.test;
  const left = [...page.left_out, ...Object.entries(plan.left_out).map(([why, amount]) => ({ count: amount, why: LEFT_OUT[why] ?? why }))];
  const { answer, origin } = page;
  const create = async () => {
    setBusy(true);
    setFailed("");
    try {
      const { project } = await post<{ project: string }>(`/traces/${id}/use-case`, { ...choices, even, name: naming.name, goal: plan.goal, training_prompt: plan.training_prompt });
      await reload();
      choose(project);
      router.push("/new/");
    } catch (problem) {
      setFailed(messageOf(problem));
      setBusy(false);
    }
  };
  return (
    <>
      <div className="look"><h1 className="big" tabIndex={-1}>{plan.refusal ? "This can't make a use case yet" : `${plural(all, unit === "examples" ? "example is" : "conversation is", unit === "examples" ? "examples are" : "conversations are")} ready`}</h1><p className="fit num">{plan.refusal || <>{origin.id ? <OutLink href={origin.link!}>{origin.id}</OutLink> : page.name}. Nothing has been trained or spent yet.</>}</p></div>
      <AnswerHills answer={plan.learns.length > 0 ? { ...answer, hills: plan.learns } : answer} seed={page.size} note={plan.learns.length > 0 ? "What it learns from." : ""} />
      <div className="shares" aria-hidden>{SHARES.map(([kind]) => <i key={kind} data-k={kind} style={{ flex: shares[kind] }} />)}</div>
      <dl className="share-list">
        {SHARES.map(([kind, name]) => <div key={kind}><dt><i data-k={kind} />{name}</dt><dd className="num">{count(shares[kind])}</dd></div>)}
        {plan.cut > 0 && <div className="left"><dt>Too long to read whole. The model learns the start, up to a whole answer</dt><dd className="num">{count(plan.cut)}</dd></div>}
        {left.length > 0 && <div className="left"><dt>Left out: {joined(left)}</dt><dd className="num">{count(left.reduce((sum, part) => sum + part.count, 0))}</dd></div>}
      </dl>
      {failed && <Notice tone="error">{failed}</Notice>}
      <form className="call-it" onSubmit={(event) => { event.preventDefault(); void create(); }}>
        <label>Name<input className="field" name="name" maxLength={MOST_NAME} required autoComplete="off" aria-invalid={naming.refused !== ""} value={naming.name} onChange={(event) => naming.setName(event.target.value)} /></label>
        <Button type="submit" kind="main" disabled={busy || plan.refusal !== "" || naming.refused !== "" || !naming.name.trim()}>{busy ? "Creating…" : "Create this use case"}</Button>
      </form>
      {naming.refused && <p className="refusal" role="alert">{naming.refused}</p>}
      <p className="after"><Link className="plain" href={partOf(id, "test")}>Change the shares or the goal</Link></p>
    </>
  );
}

export function TakenPage({ id, even }: { id: string; even: boolean }) {
  const page = useLoaded<OwnPage>(`/traces/${id}/summary`);
  const report = useLoaded<TraceReport>(`/traces/${id}`);
  const error = page.error || report.error;
  return (
    <div className="bringing taken">
      <Messages />
      {error ? <Notice tone="error" action={<ButtonLink href="/start/">New use case</ButtonLink>}>{error}</Notice> : page.data && report.data ? <Ready page={page.data} report={report.data} even={even} /> : <Sharing />}
    </div>
  );
}
