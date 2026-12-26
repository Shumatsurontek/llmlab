"use client";

import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";
import { Answer, Bar, Button, ButtonLink, Cell, Count, Empty, Kinds, Loading, MessageCell, More, NoRow, Note, Notes, Notice, Picker, ReplyCell, Row, Search, Split, Switch, Table, Tabs, TextButton } from "@/components/kit";
import { Page } from "@/components/page";
import { count, date, percent, upper } from "@/lib/format";
import { messageOf, post } from "@/lib/api";
import { useStudio } from "@/lib/studio-context";
import type { DataRow, DataVersion, ProjectData } from "@/lib/types";
import { useCase } from "@/lib/use-case";
import { useLoaded } from "@/lib/use-loaded";

const PAGE = 100;
const EXAMPLES = "examples";
const LANGUAGES: Record<string, string> = { en: "English", fr: "French" };
const NOT_GIVEN = "not given";
type Use = "" | "learn" | "aside";
type Line = { message: string; history?: { role: string; content: string }[]; answer: string; meaning?: string; kind: string; aside?: boolean };

const plain = (text: string) => text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");

/** Who checked a version. Automatic checks are never presented as a person's approval. */
function checkedBy(version: DataVersion): string {
  if (version.approved_by_person === 0) return "Checked automatically. No person has read them.";
  return version.approved_by_person === version.train + version.validation ? "A person approved each one." : `A person approved ${count(version.approved_by_person)}, the others were checked automatically.`;
}

/** Empty when nobody said the language, as in examples made from traces. */
function languagesOf(version: DataVersion): string {
  if (Object.keys(version.summary.language).every((name) => name === NOT_GIVEN)) return "";
  const all = Object.values(version.summary.language).reduce((sum, amount) => sum + amount, 0);
  return `${Object.entries(version.summary.language).sort((a, b) => b[1] - a[1]).map(([name, amount]) => `${percent(amount / all)} ${LANGUAGES[name] ?? name}`).join(", ")}. `;
}

function Lines({ lines, examples }: { lines: Line[]; examples: boolean }) {
  const useful = useCase();
  const [kind, setKind] = useState("");
  const [use, setUse] = useState<Use>("");
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(PAGE);
  const found = useMemo(() => {
    const wanted = plain(search.trim());
    return lines.filter((line) => (!use || Boolean(line.aside) === (use === "aside")) && (!wanted || plain(`${line.history?.map((turn) => turn.content).join(" ") ?? ""} ${line.message} ${line.answer} ${line.meaning ?? ""}`).includes(wanted)));
  }, [lines, search, use]);
  const kinds = useMemo(() => {
    const totals = new Map<string, number>();
    for (const line of lines) totals.set(line.kind, (totals.get(line.kind) ?? 0) + 1);
    return [...totals].sort((a, b) => b[1] - a[1]).map(([name]) => name);
  }, [lines]);
  const shown = found.filter((line) => !kind || line.kind === kind);
  const again = <T,>(set: (value: T) => void) => (value: T) => { set(value); setLimit(PAGE); };
  const clear = () => { setKind(""); setUse(""); setSearch(""); setLimit(PAGE); };
  const option = (name: string, amount: number) => ({ value: name, label: name || "All types", count: count(amount) });
  const left = shown.length - limit;
  return (
    <Split>
      <Kinds label="Type" value={kind} onChange={again(setKind)} options={[option("", found.length), ...kinds.map((name) => option(name, found.filter((line) => line.kind === name).length))]} />
      <section>
        <Bar>
          <Search placeholder="Search" aria-label="Search messages and answers" value={search} onChange={(event) => again(setSearch)(event.target.value)} />
          {(search || kind || use) && <Count>{count(shown.length)} of {count(lines.length)}</Count>}
          {examples && <Switch label="Use" value={use} onChange={(value) => again(setUse)(value as Use)} options={[{ value: "", label: "All" }, { value: "learn", label: "To learn from" }, { value: "aside", label: "Kept aside" }]} />}
        </Bar>
        <Table label="Messages" least={examples ? 560 : 720} columns={examples ? [{ label: "Message" }, { label: "Answer", width: useful.short ? 148 : "44%" }, { label: "Type", width: 128 }, { label: "", name: "Use", width: 88 }] : [{ label: "Message" }, ...(useful.judged ? [{ label: useful.expected, width: 236 }] : []), { label: useful.judged ? "Example answer" : useful.expected, width: useful.short ? 132 : "44%" }, { label: "Type", width: 128 }]}>
          {shown.slice(0, limit).map((line, index) => (
            <Row key={index}>
              <MessageCell history={line.history}>{line.message}</MessageCell>
              {!examples && useful.judged && <Cell tone="quiet" tip={upper(line.meaning ?? "")}>{upper(line.meaning ?? "")}</Cell>}
              <ReplyCell>{line.answer}</ReplyCell>
              <Cell tone="quiet">{line.kind}</Cell>
              {examples && <Cell tone="quiet">{line.aside ? "Kept aside" : ""}</Cell>}
            </Row>
          ))}
          {shown.length === 0 && <NoRow span={4}>Nothing matches. <TextButton onClick={clear}>Clear the filters</TextButton></NoRow>}
        </Table>
        {left > 0 && <More onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, left)} more</More>}
      </section>
    </Split>
  );
}

function Examples({ project, data }: { project: string; data: ProjectData }) {
  const [chosen, setChosen] = useState(data.versions[0]!.version);
  const version = data.versions.find((entry) => entry.version === chosen)!;
  const { pipeline_id: run, loop, left_out: left } = version.made_by;
  const { data: found, error } = useLoaded<{ rows: DataRow[] }>(`/projects/${project}/data/${chosen}`);
  const lines = useMemo(() => (found?.rows ?? []).map((row): Line => ({ message: row.question, history: row.history, answer: row.answer, kind: data.topics[row.topic] ?? (row.topic || "Not given"), aside: row.validation })), [found, data.topics]);
  return (
    <>
      {left > 0 && <Notice tone="quiet" action={<ButtonLink href={`/run/?id=${run}&loop=${loop}&step=approve&view=doubtful`}>Review {left === 1 ? "it" : "them"}</ButtonLink>}>{count(left)} doubtful {left === 1 ? "example" : "examples"} stayed out of set {version.version}.</Notice>}
      <Answer title={`${count(version.train)} examples to learn from, ${count(version.validation)} kept aside`}>
        {checkedBy(version)} {languagesOf(version)}The ones kept aside show whether the model learns or memorizes.
      </Answer>
      {data.versions.length > 1 && <Bar><Picker label="Set of examples" value={String(chosen)} onChange={(value) => setChosen(Number(value))} options={data.versions.map((entry) => ({ value: String(entry.version), label: `Set ${entry.version}, ${date(entry.created_at)}` }))} /></Bar>}
      {error && <Notice tone="error">{error}</Notice>}
      {found ? <Lines key={chosen} lines={lines} examples /> : !error && <Loading />}
      {version.summary.notices.length > 0 && <Notes items={version.summary.notices} />}
    </>
  );
}

/** Without examples yet: take the ones that come with the use case, or have Claude write some. */
function First({ project }: { project: string }) {
  const { studio, project: known, reload } = useStudio();
  const router = useRouter();
  const [error, setError] = useState("");
  const ready = known?.starters ?? 0;
  const here = known && studio ? known.waiting[studio.writer] + known.approved[studio.writer] : 0;
  const write = <ButtonLink kind={ready > 0 || here > 0 ? undefined : "main"} href="/new/">Write examples</ButtonLink>;
  const take = async () => {
    try {
      await post(`/projects/${project}/starters`);
      await reload();
      router.push("/new/?examples=0");
    } catch (problem) {
      setError(messageOf(problem));
    }
  };
  if (here > 0) return <Empty title={`${count(here)} examples wait for their first run`}>You read and approve them in the run, before any training.</Empty>;
  return (
    <>
      {error && <Notice tone="error">{error}</Notice>}
      <Empty title="No examples yet" action={ready > 0 ? <Bar><Button kind="main" onClick={() => void take()}>Use the {count(ready)} ready examples</Button>{write}</Bar> : write}>
        {ready > 0 ? `This use case comes with ${count(ready)} examples, made by a program from ready patterns, without a model. They are free. You approve them before any training.` : `Claude writes the first ${count(known?.default_examples ?? 0)}. You approve them before any training.`}
      </Empty>
    </>
  );
}

function Data({ project, data }: { project: string; data: ProjectData }) {
  const tests = [...data.tests].sort((a, b) => Number(b.main) - Number(a.main));
  const [set, setSet] = useState(EXAMPLES);
  const { project: known, studio } = useStudio();
  const waits = studio && known ? known.waiting[studio.writer] + known.approved[studio.writer] > 0 : false;
  const newest = data.versions[0];
  const test = tests.find((entry) => entry.id === set);
  const lines = useMemo(() => (test?.rows ?? []).map((row): Line => ({ message: row.prompt, history: row.history, answer: row.reference, meaning: row.meaning, kind: row.kind })), [test]);
  return (
    <Page
      title="Data" actions={newest || waits ? <ButtonLink kind="main" href="/new/?examples=0">Train with these examples</ButtonLink> : <ButtonLink kind="main" href="/new/">Write examples</ButtonLink>}
      tabs={<Tabs label="Set" value={set} onChange={setSet} options={[{ value: EXAMPLES, label: newest ? `Examples, ${count(newest.train + newest.validation)}` : "Examples" }, ...tests.map((entry) => ({ value: entry.id, label: `${entry.name}, ${entry.rows.length}` }))]} />}
    >
      {test ? (
        <>
          <Answer title={`${test.rows.length} messages it never learns from`}>{test.main ? "This test decides which version is better. " : ""}{test.note} Examples too close to it are left out.</Answer>
          <Lines key={test.id} lines={lines} examples={false} />
        </>
      ) : newest ? <Examples project={project} data={data} /> : (
        <><First project={project} /><Note>The tests are ready: open them above.</Note></>
      )}
    </Page>
  );
}

export default function DataPage() {
  const project = useStudio().project?.id;
  const { data, error } = useLoaded<ProjectData>(project ? `/projects/${project}/data` : "");
  if (!data || !project) return <Page title="Data">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  return <Data project={project} data={data} />;
}
