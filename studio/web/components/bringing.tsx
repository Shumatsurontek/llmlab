"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Columns } from "@/components/columns";
import { LicenceLine } from "@/components/datasets";
import { USUAL, writingCost } from "@/components/drafts";
import { Button, Notice, OutLink, Picker, PlainButton } from "@/components/kit";
import { AnswerHills, EVENED, Evening, readsWith, Rows, Told } from "@/components/teaches";
import { Page } from "@/components/page";
import { type Asked as Taken, NotTaken, Taking, useTaking } from "@/components/taking";
import { messageOf, post } from "@/lib/api";
import { count, plural, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import { useTalk } from "@/lib/talk";
import type { ChosenDatasets, ColumnsChosen, DatasetPage, DatasetSummary, Licence } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

type Way = { href: string; label: string };
export const TO_START: Way = { href: "/start/", label: "Datasets" };
const ONLY_PART = "default";
const publisherOf = (id: string) => (id.includes("/") ? id.split("/")[0]! : "Hugging Face");
const nameOf = (id: string) => (id.split("/").at(-1) ?? id).replace(/[-_]+/g, " ");

type Asked = { config: string; split: string; chosen: ColumnsChosen | null };

/** One dataset, asked again after each choice of a part or of its columns. The last answer stays meanwhile. */
function useDataset(dataset: string, start: string) {
  const [asked, setAsked] = useState<Asked>({ config: start, split: "", chosen: null });
  const [page, setPage] = useState<DatasetPage | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(true);
  const [tries, setTries] = useState(0);
  useEffect(() => {
    let current = true;
    setError("");
    setBusy(true);
    setPage((known) => (known?.about.id === dataset && asked.chosen ? known : null));
    post<DatasetPage>("/datasets/summary", { dataset, ...asked })
      .then((found) => current && setPage(found))
      .catch((problem) => current && setError(messageOf(problem)))
      .finally(() => current && setBusy(false));
    return () => { current = false; };
  }, [dataset, asked, tries]);
  return { page, error, busy, ask: setAsked, again: () => setTries((before) => before + 1) };
}

/** The whole sentence when there is something to think about, else the name of the licence on this copy, and that of the original when it differs. */
const LicenceOf = ({ licence }: { licence: Licence }) => (
  <Told name="Licence" care={licence.care}>
    {licence.short}
    <span data-tip={licence.line}>{licence.care ? <LicenceLine licence={licence} /> : <><OutLink href={licence.link}>{licence.name}</OutLink>, as written on this copy{licence.original && <>. Its original is under <OutLink href={licence.original_link}>{licence.original}</OutLink></>}</>}</span>
  </Told>
);

/** What the page is about, then its sentence. `band` keeps the place of the hills while the rows are read. */
export const Closed = ({ from, title, line, care, band }: { from?: React.ReactNode; title: string; line?: React.ReactNode; care?: boolean; band?: boolean }) => (
  <>
    <div className="look">{from && <p className="from">{from}</p>}<h1 className="big" tabIndex={-1}>{title}</h1>{line && <p className="fit" data-care={care || undefined} role="status">{line}</p>}</div>
    {band && <div className="answers-view"><div className="hills" aria-hidden /></div>}
  </>
);

/** Claude can add to a public dataset once the use case exists. It never reads what comes from the person's own files. */
function FewOfThem({ summary }: { summary: DatasetSummary }) {
  const { studio } = useStudio();
  const { model } = useTalk();
  if (!summary.few) return null;
  const most = studio?.writer === "claude" ? `, up to ${usd(writingCost(studio, model, USUAL.examples))}` : "";
  return <p className="ask-more">{plural(summary.examples, "example")} {summary.examples === 1 ? "is" : "are"} few to learn from. Once the use case exists, Claude can write {USUAL.examples} more{most}. Nothing is sent before you ask.</p>;
}

export function OneDataset({ id, part, back }: { id: string; part: string; back: Way }) {
  const router = useRouter();
  const chosenOnes = useLoaded<ChosenDatasets>("/datasets/chosen");
  const { page, error, busy, ask, again } = useDataset(id, part);
  const [column, setColumn] = useState("");
  const [picked, setPicked] = useState("");
  const [wanted, setWanted] = useState(0);
  const [even, setEven] = useState(false);
  const [choosing, setChoosing] = useState(false);
  const taking = useTaking((made) => router.push(`/taken/?${new URLSearchParams({ import: made, ...(even && { even: "1" }) })}`));
  const stuck = Boolean(page?.summary && (page.summary.stop || page.summary.answers.length === 0));
  useEffect(() => { if (stuck) setChoosing(true); }, [stuck]);

  const known = chosenOnes.data?.datasets.find((entry) => entry.dataset === id && entry.config === (page?.config || part || ONLY_PART));
  const about = page?.about;
  const name = known?.name ?? nameOf(id);
  const from = <>{name}, by {known?.by ?? publisherOf(id)} <OutLink href={about?.link ?? `https://huggingface.co/datasets/${id}`}>on Hugging Face</OutLink></>;
  const wrap = (children: React.ReactNode, actions?: React.ReactNode, notices?: React.ReactNode) => <div className="bringing"><Page title={name} back={back} actions={actions} notices={notices}>{children}</Page></div>;

  if (taking.now) return <Taking {...taking.now} onStop={taking.stop} />;
  if (taking.failed) return <NotTaken {...taking.failed} onBack={taking.forget} />;
  if (error && !page) return wrap(<Closed from={from} title="Its rows can't be read" />, undefined, <Notice tone="error" action={<Button onClick={again}>Try again</Button>}>{error}</Notice>);
  if (!page || !about) return wrap(<Closed from={from} title="Reading its rows" line="Hugging Face sends them to this Mac. It can take a few seconds." band />);
  const licence = <LicenceOf licence={about.licence} />;
  if (about.problem) return wrap(<><Closed from={from} title={about.gated ? "This dataset asks you to accept its terms" : "The studio can't read this one"} line={about.problem} />{(!about.gated || about.licence.name) && <dl className="told">{licence}</dl>}</>);

  const move = (config: string, split = "") => { setColumn(""); setPicked(""); setEven(false); setChoosing(false); ask({ config, split, chosen: null }); };
  const splits = about.parts.find((entry) => entry.name === page.config)?.splits ?? [];
  const parts = about.parts.length > 1 && <Told name="Part"><Picker label="Part" value={page.config} onChange={(config) => move(config)} options={[...(page.config ? [] : [{ value: "", label: "Choose" }]), ...about.parts.map((entry) => ({ value: entry.name, label: entry.label }))]} /></Told>;
  const places = splits.length > 1 && <Told name="From"><Picker label="From" value={page.split} onChange={(split) => move(page.config, split)} options={splits.map((entry) => ({ value: entry.name, label: entry.name }))} /></Told>;
  const { summary } = page;
  if (!summary) return wrap(<><Closed from={from} title={`Which of its ${count(about.parts.length)} parts?`} line={`It holds ${about.languages}. Choose the part in your language.`} /><dl className="told alone">{parts}{licence}</dl></>);

  const answer = summary.answers.find((entry) => entry.column === column) ?? summary.answers[0];
  const problem = error && <Notice tone="error" action={<Button onClick={again}>Try again</Button>}>{error}</Notice>;
  if (choosing || stuck || !answer) return wrap(
    <><Columns from={from} summary={summary} busy={busy} onChange={(chosen) => { setColumn(""); setPicked(""); setEven(false); ask({ config: page.config, split: page.split, chosen }); }} /><dl className="told alone">{parts}{places}{licence}</dl></>,
    <Button kind="main" disabled={busy || stuck || !answer} onClick={() => setChoosing(false)}>Look at the examples</Button>,
    problem,
  );

  const every = summary.examples < summary.rows;
  const amount = answer.amounts.includes(wanted) ? wanted : answer.amounts.at(-1)!;
  const sizeOf = (value: number) => (every && value === summary.rows ? summary.examples : value);
  const none = about.licence.name === "";
  const asked: Taken = { dataset: about.id, config: page.config, split: page.split, chosen: answer.chosen, rows: amount, labels: answer.keeps.length > 0 ? answer.keeps : null };
  const watch = [...summary.watch, ...answer.watch];
  const uneven = answer.uneven && !even;
  const beside = [...answer.chosen.more, ...(answer.chosen.choices ? ["choices"] : [])];
  return wrap(
    <>
      <Closed from={from} title={answer.title} line={even && answer.uneven ? EVENED : answer.why} care={uneven || answer.keeps.length > 0 || answer.stop !== ""} />
      <AnswerHills answer={answer} even={even && answer.uneven} seed={summary.rows} picked={picked} onPick={setPicked} />
      <div className="two">
        <Rows key={`${answer.column} ${picked}`} answer={answer} reads={readsWith(beside)} picked={picked} onEvery={() => setPicked("")} />
        <dl className="told">
          <Told name="Examples" num>{count(summary.examples)}</Told>
          {parts}
          {summary.languages.length > 0 && <Told name="Language">{summary.languages.join(", ")}</Told>}
          {licence}
          {watch.length > 0 && <Told name="Watch" care>{watch.map((note) => <p key={note}>{note}</p>)}</Told>}
          <Told name="It answers">
            <div className="others" role="radiogroup" aria-label="It answers">{summary.answers.map((entry) => <label key={entry.column}><input type="radio" className="radio" name="answer" value={entry.column} checked={entry === answer} onChange={() => { setColumn(entry.column); setPicked(""); setEven(false); }} />{entry.says}</label>)}</div>
            <PlainButton onClick={() => setChoosing(true)}>Other columns</PlainButton>
          </Told>
          {answer.uneven && <Evening even={even} onEven={setEven} />}
          <Told name="Take">{answer.amounts.length > 1 ? <Picker label="Examples to take" value={String(amount)} onChange={(value) => setWanted(Number(value))} options={answer.amounts.map((value) => ({ value: String(value), label: count(sizeOf(value)) }))} /> : `All ${count(sizeOf(amount))}`}<span>1 in 10 is kept aside, and {page.tests.length > 0 ? `its own ${page.tests[0]} part is the test` : "some are the test"}</span></Told>
        </dl>
      </div>
      <FewOfThem summary={summary} />
    </>,
    <Button kind={none ? undefined : "main"} disabled={busy || page.offline || answer.stop !== ""} onClick={() => taking.take(asked)}>{none ? "Take them anyway" : `Take ${plural(sizeOf(amount), "example")}`}</Button>,
    <>{problem}{page.offline && <Notice tone="quiet" action={<Button onClick={again}>Try again</Button>}>Hugging Face doesn&apos;t answer. This is what your last visit read.</Notice>}</>,
  );
}
