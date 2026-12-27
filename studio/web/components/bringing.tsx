"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Columns } from "@/components/columns";
import { USUAL, writingCost } from "@/components/drafts";
import { Button, Notice, OutLink, Picker, PlainButton } from "@/components/kit";
import { FirstRows, Kept, KeptOf, Needs, Picks, SelectedRows, Subsets, TotalOf } from "@/components/selecting";
import { AnswerHills, EVENED, Evening, readsWith, Rows, Told } from "@/components/teaches";
import { Page } from "@/components/page";
import { type Asked as Taken, NotTaken, Taking, useTaking } from "@/components/taking";
import { messageOf, post } from "@/lib/api";
import { count, plural, usd } from "@/lib/format";
import { alone, hasChoices, keptNow, notTold, spaced, ticked, withAsked } from "@/lib/selection";
import { useStudio } from "@/lib/studio-context";
import { useTalk } from "@/lib/talk";
import type { ChosenDatasets, ColumnsChosen, DatasetPage, DatasetParts, DatasetSummary, RowsKept } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";
import { untrainedSaid } from "@/lib/worth";

type Way = { href: string; label: string };
export const TO_START: Way = { href: "/start/", label: "Datasets" };
const ONLY_PART = "default";
const SLOW_MS = 5000;
const publisherOf = (id: string) => (id.includes("/") ? id.split("/")[0]! : "Hugging Face");
const nameOf = (id: string) => (id.split("/").at(-1) ?? id).replace(/[-_]+/g, " ");

type Asked = { config: string; split: string; chosen: ColumnsChosen | null; selection: RowsKept | null; take: number };

/** One dataset, asked again after each choice of a part or of its columns. The last answer stays meanwhile. */
function useDataset(dataset: string, start: string) {
  const [asked, setAsked] = useState<Asked>({ config: start, split: "", chosen: null, selection: null, take: 0 });
  const [page, setPage] = useState<DatasetPage | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(true);
  const [tries, setTries] = useState(0);
  useEffect(() => {
    let current = true;
    setError("");
    setBusy(true);
    setPage((known) => (known?.about.id === dataset && (asked.chosen || asked.selection || asked.take > 0) ? known : null));
    post<DatasetPage>("/datasets/summary", { dataset, ...asked })
      .then((found) => current && setPage(found))
      .catch((problem) => current && setError(messageOf(problem)))
      .finally(() => current && setBusy(false));
    return () => { current = false; };
  }, [dataset, asked, tries]);
  return { page, error, busy, asked, ask: setAsked, again: () => setTries((before) => before + 1) };
}

/** True once an answer takes longer than counting does: the rows are then being read again. */
function useSlow(busy: boolean) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (!busy) return setSlow(false);
    const timer = window.setTimeout(() => setSlow(true), SLOW_MS);
    return () => window.clearTimeout(timer);
  }, [busy]);
  return slow;
}

/** The parts and the first rows, which come before the rows are measured. The page does without them when they fail. */
function useParts(dataset: string, config: string) {
  const [told, setTold] = useState<DatasetParts | null>(null);
  useEffect(() => {
    let current = true;
    post<DatasetParts>("/datasets/parts", { dataset, config, split: "" }).then((found) => current && setTold(found)).catch(() => {});
    return () => { current = false; };
  }, [dataset, config]);
  return told;
}

/** What the page is about, then its sentence. `band` keeps the place of the hills while the rows are read. */
export const Closed = ({ from, title = "", line, more, care, busy, band }: { from?: React.ReactNode; title?: string; line?: React.ReactNode; more?: string; care?: boolean; busy?: boolean; band?: boolean }) => (
  <>
    {title && <div className="look">{from && <p className="from">{from}</p>}<h1 className="big" tabIndex={-1}>{title}</h1>{line && <p className="fit" data-care={care || undefined} aria-busy={busy || undefined} role="status">{line}</p>}{more && <p className="fit">{more}</p>}</div>}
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
  const { page, error, busy, asked: now, ask, again } = useDataset(id, part);
  const early = useParts(id, now.config);
  const slow = useSlow(busy);
  const [only, setOnly] = useState("");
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
  const wrap = (children: React.ReactNode, actions?: React.ReactNode, notices?: React.ReactNode, total?: React.ReactNode) => <div className="bringing"><Page title={name} back={back} actions={actions} notices={notices} total={total}>{children}</Page></div>;
  const move = (config: string, split = "") => { setColumn(""); setPicked(""); setEven(false); setChoosing(false); setOnly(""); setWanted(0); ask({ config, split, chosen: null, selection: null, take: 0 }); };
  const subsets = early && early.parts.length > 1 && <Subsets parts={early.parts} value={now.config || early.config} onChange={(config) => move(config)} />;

  if (taking.now) return <Taking {...taking.now} onStop={taking.stop} />;
  if (taking.failed) return <NotTaken {...taking.failed} onBack={taking.forget} />;
  if (error && !page) return wrap(<Closed from={from} title="Its rows can't be read" />, undefined, <Notice tone="error" action={<Button onClick={again}>Try again</Button>}>{error}</Notice>);
  if (!page || !about) return wrap(<><Closed from={from} title="Reading its rows" line="Hugging Face sends them to this Mac, which measures each one. It can take half a minute." />{subsets}<Closed band />{early && early.config === (now.config || early.config) && <FirstRows rows={early.rows} />}</>);
  if (about.problem) return wrap(<><Closed from={from} title={about.gated ? "This dataset asks you to accept its terms" : "The studio can't read this one"} line={about.problem} /></>);

  const splits = about.parts.find((entry) => entry.name === page.config)?.splits ?? [];
  const sizes = new Map(early?.parts.map((entry) => [entry.name, entry.rows]));
  const parts = about.parts.length > 1 && <Told name="Part"><Picker label="Part" value={page.config} onChange={(config) => move(config)} options={[...(page.config ? [] : [{ value: "", label: "Choose" }]), ...about.parts.map((entry) => ({ value: entry.name, label: `${spaced(entry.label)}${sizes.has(entry.name) ? `, ${count(sizes.get(entry.name)!)}` : ""}` }))]} /></Told>;
  const places = splits.length > 1 && <Told name="From"><Picker label="From" value={page.split} onChange={(split) => move(page.config, split)} options={splits.map((entry) => ({ value: entry.name, label: entry.name }))} /></Told>;
  const { summary } = page;
  const already = untrainedSaid(page.already);
  if (!summary) return wrap(<><Closed from={from} title={`Which of its ${count(about.parts.length)} parts?`} line={`It holds ${about.languages}. Choose the part in your language.`} /><dl className="told alone">{parts}</dl></>);

  const answer = summary.answers.find((entry) => entry.column === column) ?? summary.answers[0];
  const problem = error && <Notice tone="error" action={<Button onClick={again}>Try again</Button>}>{error}</Notice>;
  if (choosing || stuck || !answer) return wrap(
    <><Columns from={from} summary={summary} busy={busy} onChange={(chosen) => { setColumn(""); setPicked(""); setEven(false); ask({ config: page.config, split: page.split, chosen, selection: null, take: 0 }); }} />{(parts || places) && <dl className="told alone">{parts}{places}</dl>}</>,
    <Button kind="main" disabled={busy || stuck || !answer} onClick={() => setChoosing(false)}>Look at the examples</Button>,
    problem,
  );

  const every = summary.examples < summary.rows;
  const amount = [wanted, summary.selection?.take].find((rows) => rows && answer.amounts.includes(rows)) || answer.amounts.at(-1)!;
  const sizeOf = (value: number) => (every && value === summary.rows ? summary.examples : value);
  const asked: Taken = { dataset: about.id, config: page.config, split: page.split, chosen: answer.chosen, rows: amount, labels: answer.keeps.length > 0 ? answer.keeps : null, chosen_rows: summary.selection ? keptNow(summary.selection) : null };
  const watch = [...summary.watch, ...answer.watch];
  const uneven = answer.uneven && !even;
  const beside = [...answer.chosen.more, ...(answer.chosen.choices ? ["choices"] : [])];
  const selection = summary.selection && (busy ? withAsked(summary.selection, now.selection) : summary.selection);
  const offline = page.offline && <Notice tone="quiet" action={<Button onClick={again}>Try again</Button>}>Hugging Face doesn&apos;t answer. This is what your last visit read.</Notice>;
  if (selection && (now.selection !== null || (answer.goal !== "sort" && hasChoices(selection)))) {
    const change = (next: RowsKept) => ask({ ...now, config: page.config, split: page.split, selection: next });
    const main = selection.columns.find((entry) => entry.name === selection.main);
    const none = !busy && selection.examples === 0;
    return wrap(
      <>
        <Closed from={from} title={none ? "No row is kept" : answer.title} busy={busy && !slow} line={slow ? "Reading its rows again. It can take half a minute." : <><KeptOf selection={summary.selection!} rows={summary.rows} />{!selection.asks && <><br /><Needs {...selection} /></>}</>} more={already} />
        {main ? <Kept column={main} seed={summary.rows} only={only} onOnly={setOnly} onTick={(value, on) => change(ticked(keptNow(selection), main, value, on))} /> : !none && <AnswerHills answer={answer} seed={summary.rows} />}
        <div className="two choosing" aria-busy={busy}>
          <SelectedRows key={`${page.config} ${only}`} selection={selection} only={only} onEvery={() => setOnly("")} onAlone={() => main && change(alone(keptNow(selection), main, only))} />
          <Picks selection={selection} amounts={answer.amounts} amount={amount} own={page.tests[0] ?? ""} notes={notTold(watch)} columns={{ value: [...new Set([answer.chosen.messages || answer.chosen.question, ...beside, answer.chosen.answer])].filter(Boolean).join(", "), onOther: () => setChoosing(true) }} onChange={change} onAmount={(value) => { setWanted(value); ask({ ...now, config: page.config, split: page.split, selection: keptNow(selection), take: value }); }}>
            {parts}{places}
            {summary.answers.length > 1 && <Told name="It answers"><div className="others" role="radiogroup" aria-label="It answers">{summary.answers.map((entry) => <label key={entry.column}><input type="radio" className="radio" name="answer" value={entry.column} checked={entry === answer} onChange={() => ask({ ...now, config: page.config, split: page.split, chosen: entry.chosen })} />{entry.says}</label>)}</div></Told>}
          </Picks>
        </div>
      </>,
      <Button kind="main" disabled={busy || page.offline || none || selection.asks !== "" || answer.stop !== ""} onClick={() => taking.take(asked)}>{none ? "Nothing to take" : `Take ${plural(amount, "row")}`}</Button>,
      <>{problem}{offline}</>,
      <TotalOf training={selection.training} />,
    );
  }
  return wrap(
    <>
      <Closed from={from} title={answer.title} line={<>{even && answer.uneven ? EVENED : answer.why}{summary.selection?.every && summary.selection.take === amount && <><br /><Needs {...summary.selection} /></>}</>} more={already} care={uneven || answer.keeps.length > 0 || answer.stop !== ""} />
      <AnswerHills answer={answer} even={even && answer.uneven} seed={summary.rows} picked={picked} onPick={setPicked} />
      <div className="two">
        <Rows key={`${answer.column} ${picked}`} answer={answer} reads={readsWith(beside)} picked={picked} onEvery={() => setPicked("")} />
        <dl className="told">
          <Told name="Examples" num>{count(summary.examples)}</Told>
          {parts}
          {summary.languages.length > 0 && <Told name="Language">{summary.languages.join(", ")}</Told>}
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
    <Button kind="main" disabled={busy || page.offline || answer.stop !== ""} onClick={() => taking.take(asked)}>{`Take ${plural(sizeOf(amount), "row")}`}</Button>,
    <>{problem}{offline}</>,
  );
}
