"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import { Answer, Area, Button, ButtonLink, Cell, Choices, Code, Empty, Facts, Field, Fold, Kinds, Loading, More, NoRow, Note, Notes, Notice, OutLink, Paragraph, Parts, PickCell, Reading, Row, Section, Settings, Split, Table } from "@/components/kit";
import { LicenceLine } from "@/components/datasets";
import { Page } from "@/components/page";
import { hrefOfOwn } from "@/components/pairs";
import { AddFiles, Conversation, DeleteImport, Duo, type Learning, Made, Reader, Share, Side, useFiles, useMask } from "@/components/traces";
import { useNames } from "@/components/names";
import { Naming, useNaming } from "@/components/naming";
import { get, messageOf, post, remove } from "@/lib/api";
import { count, date, gapSeen, plural, size } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { TraceChoices, TraceGroup, TraceLine, TracePlan, TraceReport, Traces } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const PARTS = [{ value: "read", label: "Conversations" }, { value: "private", label: "Private details" }, { value: "learn", label: "What to learn" }, { value: "test", label: "Test" }];
const NEXT: Record<string, [string, string]> = { read: ["private", "Check private details"], private: ["learn", "Choose what to learn"], learn: ["test", "Set the test aside"], test: ["create", "Name the use case"] };
const GROUPS: Record<TraceGroup, string> = { usable: "Can be used", no_answer: "No answer", repeated: "Repeated", too_long: "Too long", unreadable: "Not understood" };
const TO_READ = 20;
const KINDS_SHOWN = 12;
const PLAN_DELAY_MS = 200;
const MOST_NAME = 60;
const MOST_PROMPT = 4_000;
const isPublic = (report: TraceReport) => report.origin.kind === "hub";
const RATED: Record<string, string> = { good: "Good", bad: "Bad" };

const RIGHT: Record<TracePlan["form"], string> = { calls: "The right tool, with every value right.", labels: "The label must be exactly the right one.", many_labels: "", numbers: "The right number, written as agreed. A right number in another form is counted apart.", text: "It must follow each of your rules. The first one: it says the same thing as the right answer." };

type Chosen = TraceChoices & { kind: Learning["kind"]; system: string };
const hrefOf = (id: string) => (part: string) => `/traces/?import=${id}&part=${part}`;
const total = (amounts: Record<string, number>) => Object.values(amounts).reduce((sum, amount) => sum + amount, 0);

const asKind = (value: string | null): Learning["kind"] => (value === "calls" || value === "text" ? value : null);

/** The choices stay while the page is open, and after a reload. */
function useChosen(report: TraceReport, kind: Learning["kind"]): [Chosen, (change: Partial<Chosen>) => void] {
  const key = `studio-traces-${report.id}`;
  const usual: Chosen = { ...report.usual, test: report.test_sizes.filter((amount) => amount <= report.usual.test).at(-1) ?? report.test_sizes[0]!, kind: null, system: "" };
  const [chosen, setChosen] = useState<Chosen>(() => {
    const kept = sessionStorage.getItem(key);
    const found = { ...usual, ...(kept && (JSON.parse(kept) as Partial<Chosen>)), ...(kind && { kind }) };
    return report.test_sizes.includes(found.test) ? found : { ...found, test: usual.test };
  });
  useEffect(() => sessionStorage.setItem(key, JSON.stringify(chosen)), [key, chosen]);
  return [chosen, useCallback((change) => setChosen((known) => ({ ...known, ...change })), [])];
}

/** What the choices would make, asked again a moment after each change. */
function usePlan(report: TraceReport, chosen: Chosen) {
  const [plan, setPlan] = useState<TracePlan | null>(null);
  const [error, setError] = useState("");
  const [behind, setBehind] = useState(true);
  useEffect(() => {
    let current = true;
    setBehind(true);
    const timer = window.setTimeout(() => {
      post<TracePlan>(`/traces/${report.id}/plan`, chosen)
        .then((found) => { if (current) { setPlan(found); setError(""); } })
        .catch((problem) => current && setError(messageOf(problem)))
        .finally(() => current && setBehind(false));
    }, PLAN_DELAY_MS);
    return () => { current = false; window.clearTimeout(timer); };
  }, [report, chosen]);
  return { plan, error, behind };
}

/** The newest conversations of a group, a page at a time. */
function useLines(report: TraceReport, group: TraceGroup) {
  const [lines, setLines] = useState<TraceLine[] | null>(null);
  const [error, setError] = useState("");
  const [left, setLeft] = useState(0);
  const path = `/traces/${report.id}/conversations?group=${group}`;
  useEffect(() => {
    let current = true;
    setLines(null);
    setError("");
    get<{ total: number; rows: TraceLine[] }>(`${path}&after=0`)
      .then((found) => { if (current) { setLines(found.rows); setLeft(found.total - found.rows.length); } })
      .catch((problem) => current && setError(messageOf(problem)));
    return () => { current = false; };
  }, [path, report]);
  const more = () => get<{ total: number; rows: TraceLine[] }>(`${path}&after=${lines!.length}`)
    .then((found) => { setLines([...lines!, ...found.rows]); setLeft(found.total - lines!.length - found.rows.length); })
    .catch((problem) => setError(messageOf(problem)));
  return { lines, left, error, more };
}

function Read({ report, naming }: { report: TraceReport; naming: React.ReactNode }) {
  const [group, setGroup] = useState<TraceGroup>("usable");
  const [picked, setPicked] = useState("");
  const { lines, left, error, more } = useLines(report, group);
  const shown = lines?.find((line) => line.id === picked) ?? lines?.[0];
  const dated = lines?.some((line) => line.at);
  const rated = lines?.some((line) => line.rated);
  const rows = isPublic(report);
  const said = rows ? "row" : "conversation";
  const several = !rows || lines?.some((line) => line.turns > 2);
  const columns = [{ label: several ? "First message" : "Message" }, ...(several ? [{ label: "Turns", width: 64, end: true }] : []), ...(rated ? [{ label: "Rated", width: 64 }] : []), ...(dated ? [{ label: "Date", width: 104, end: true }] : [])];
  const groups = (Object.keys(GROUPS) as TraceGroup[]).filter((name) => name === "usable" || report.groups[name] > 0);
  const notUsed = report.files.flatMap((file) => Object.entries(file.not_used).map(([what, amount]) => `${file.name}: ${count(amount)} ${what} left out.`));
  const { usable, too_long: long } = report.groups;
  return (
    <>
      {isPublic(report) ? (
        <Answer title={`${count(usable)} of ${count(report.conversations)} rows can be used`}>From <OutLink href={report.origin.link!}>{report.origin.id!}</OutLink>, part {report.origin.config}. {report.published_test > 0 ? `${count(report.published_test)} of them come from its own ${report.origin.test_split} part, and are only for the test.` : "It has no usable test of its own, so some rows will become one."}</Answer>
      ) : <Answer title={`${count(usable)} of ${count(report.conversations)} conversations can be used`}>From {report.files.map((file) => file.name).join(", ")}. Everything on these pages stays on this Mac.</Answer>}
      {naming}
      <Split>
        <Kinds label={rows ? "Which rows" : "Which conversations"} value={group} onChange={(value) => { setGroup(value as TraceGroup); setPicked(""); }} options={groups.map((name) => ({ value: name, label: GROUPS[name], count: count(report.groups[name]) }))} />
        <Side>
          <div>
            {error && <Notice tone="error">{error}</Notice>}
            {!lines ? !error && <Loading /> : (
              <Table label={rows ? "Rows" : "Conversations"} pick least={440} columns={columns}>
                {lines.map((line) => (
                  <Row key={line.id} selected={line === shown}>
                    <PickCell onPick={() => setPicked(line.id)}>{line.first || "No message from a person"}</PickCell>
                    {several && <Cell end num>{line.turns}</Cell>}
                    {rated && <Cell tone="quiet">{RATED[line.rated] ?? ""}</Cell>}
                    {dated && <Cell end num>{line.at && date(line.at)}</Cell>}
                  </Row>
                ))}
                {lines.length === 0 && <NoRow span={columns.length}>None.</NoRow>}
              </Table>
            )}
            {left > 0 && <More onClick={() => void more()}>Show {count(Math.min(left, lines!.length))} more</More>}
          </div>
          <section className="turns" aria-label={rows ? "Row" : "Conversation"}>{shown && <Conversation path={`/traces/${report.id}/conversation?id=${encodeURIComponent(shown.id)}`} />}</section>
        </Side>
      </Split>
      {long > 0 && <Note>{plural(long, said)} {long === 1 ? "has" : "have"} no answer that fits in {report.most_tokens} tokens with what comes before it. The studio doesn&apos;t train on longer texts yet.</Note>}
      <Fold title={isPublic(report) ? "How the rows were read" : "How the files were read"}>
        {report.files.map((file) => <Section key={file.name} title={[file.name, file.format, ...(file.bytes > 0 ? [size(file.bytes)] : [])].join(", ")}><Facts items={Object.entries(file.fields).map(([name, where]) => [name, <Code key={name}>{where}</Code>])} /></Section>)}
        {notUsed.length > 0 && <Notes items={notUsed} />}
        {Object.keys(report.unreadable).length > 0 && <Notes items={Object.entries(report.unreadable).map(([why, amount]) => `${plural(amount, said)} not understood. ${why}.`)} />}
      </Fold>
    </>
  );
}

function Private({ report, reload }: { report: TraceReport; reload: () => Promise<void> }) {
  const [version, setVersion] = useState(0);
  const { lines, error } = useLines(report, "usable");
  const [at, setAt] = useState(0);
  const again = useCallback(async () => { await reload(); setVersion((known) => known + 1); }, [reload]);
  const { button, form } = useMask(report.id, () => void again());
  const names = useNames(report, again);
  const found = report.details.reduce((sum, detail) => sum + detail.found, 0);
  const { found: seen, tried } = report.names_measured;
  const [ids, setIds] = useState<string[]>([]);
  useEffect(() => { if (lines) setIds((known) => (known.length > 0 ? known : [...lines].sort((a, b) => b.details - a.details).slice(0, TO_READ).map((line) => line.id))); }, [lines]);
  const made = report.project !== "";
  return (
    <>
      <Answer title={found === 0 ? "No private detail was found" : `${plural(found, "private detail is", "private details are")} replaced`}>The names and contact details it finds become invented ones. It misses some, mostly names, so read a few.</Answer>
      {!report.names_found_by_model && <Notice tone="waits">Names in the text are not masked: the model that finds them is not on this Mac. Only names in the author fields and the words you add are replaced.</Notice>}
      <Side>
        <div>
          <Table label="Private details" least={350} columns={[{ label: "Detail" }, { label: "Found", width: 64, end: true }, { label: "How sure", width: 188 }]}>
            {report.details.map((detail) => <Row key={detail.kind}><Cell>{detail.label}</Cell><Cell end num>{count(detail.found)}</Cell><Cell tone="quiet">{detail.sure}</Cell></Row>)}
          </Table>
          <Note>Names are not all found. On {tried} names in made-up messages, this Mac found {seen}. Nicknames, rare names and names in lower case are the ones it misses most.</Note>
          <Note>Nothing here goes to Claude, and these conversations never train on Modal.</Note>
          {!made && names.list}
        </div>
        {names.panel ?? (error ? <Notice tone="error">{error}</Notice> : ids.length === 0 && !lines ? <Loading /> : (
          <Reader of="Conversations to read" path={`/traces/${report.id}`} ids={ids} version={version} tools={button} start={at} onName={made ? undefined : (place, reading) => { setAt(reading); names.look(place); }}>{form}</Reader>
        ))}
      </Side>
    </>
  );
}

const LEFT_OUT: Record<string, (amount: string) => string> = {
  same_person: (amount) => `${amount} left out: they come from the same people as the test.`,
  close_to_test: (amount) => `${amount} left out: they ask almost the same as the test.`,
  not_fitting: (amount) => `${amount} left out: they hold no answer of this kind that is short enough.`,
  too_many: (amount) => `${amount} left out: the studio learns from a limited number of answers.`,
};

function Learn({ report, plan, chosen, choose }: { report: TraceReport; plan: TracePlan; chosen: Chosen; choose: (change: Partial<Chosen>) => void }) {
  const { lines } = useLines(report, "usable");
  const { good = 0, bad = 0, unrated = 0 } = report.rated;
  const mixed = plan.mixed || chosen.kind !== null;
  const rows = isPublic(report);
  const talks = !rows || "Conversation" in report.files[0]!.fields;
  const { learn, aside, test } = plan.conversations;
  const answers = plan.answers.learn;
  const cut = plan.cut > 0 ? [`${plural(plan.cut, "conversation is", "conversations are")} too long to read whole. The model learns the start, up to a whole answer.`] : [];
  const notes = [...cut, ...Object.entries(plan.left_out).flatMap(([why, amount]) => LEFT_OUT[why]?.(plural(amount, "conversation is", "conversations are")) ?? [])];
  return (
    <>
      <Answer title={plan.refusal ? (plan.mixed ? "Choose which kind of answer to learn" : "These choices can't make a use case yet") : `The model learns from ${plural(learn, rows ? "row" : "conversation")}`}>
        {plan.refusal || (rows ? "It learns to write the outlined answers." : `It copies the outlined answers, ${count(answers)} in all. The rest is only there to understand them.`)}
      </Answer>
      {report.terms.map((terms) => <Notice key={terms.provider} tone="waits" action={<OutLink href={terms.link}>Read its terms</OutLink>}>{terms.line} Its models wrote the answers of {plural(terms.conversations, "conversation")} here.</Notice>)}
      <Side>
        <div>
          {mixed && (
            <Section title="Which kind of answer">
              <Choices label="Which kind of answer" value={chosen.kind ?? ""} onChange={(kind) => choose({ kind: kind as Learning["kind"], system: "" })} options={[{ value: "calls", label: "Tool calls", note: "Right or wrong is checked by code" }, { value: "text", label: "Text", note: "A judge on this Mac reads it with your rules" }]} />
            </Section>
          )}
          {!rows && <Section title="Which conversations">
            <Choices label="Which conversations" value={chosen.rated} onChange={(rated) => choose({ rated: rated as Chosen["rated"] })} options={[
              { value: "good_or_unrated", label: bad > 0 ? "Rated good, or not rated" : "All that are not rated bad", note: bad > 0 ? `Leaves out the ${count(bad)} rated bad` : "None is rated bad", count: good + unrated },
              { value: "good", label: "Rated good only", note: good > 0 ? "Fewer, but surer" : "None is rated good", count: good, off: good === 0 },
              ...(bad > 0 ? [{ value: "all", label: "All that can be used", note: "Also teaches the bad answers", count: total(report.rated as Record<string, number>) }] : []),
            ]} />
          </Section>}
          {rows && !plan.refusal && <Section title="What it learns to write"><Facts items={[["Form", plan.form_name], ...(plan.marker ? [["Last line", <Code key="marker">{plan.marker} number</Code>] as [string, React.ReactNode]] : []), ...(plan.kinds.length > 0 ? [["Labels", `${plan.kinds.slice(0, KINDS_SHOWN).join(", ")}${plan.kinds.length > KINDS_SHOWN ? ` and ${plan.kinds.length - KINDS_SHOWN} more` : ""}`] as [string, React.ReactNode]] : []), ["Score", plan.form === "text" ? "By a judge on this Mac, with your rules" : "By code, free and instant"]]} /></Section>}
          {talks && <Section title="Which answers in them">
            <Choices label="Which answers" value={chosen.answers} onChange={(which) => choose({ answers: which as Chosen["answers"] })} options={[{ value: "every", label: "Every answer" }, { value: "last", label: "Only the last one", note: "When the earlier ones are just questions" }]} />
          </Section>}
          {!plan.refusal && <Note>{plan.published ? `The test takes ${count(test)} rows of the ${report.origin.test_split} part` : `The test takes ${count(test)} of the others`}, and {count(aside)} are kept aside to follow the training.</Note>}
          <Notes items={notes} />
        </div>
        {lines ? <Reader of="What is learned" one={rows ? "Row" : undefined} path={`/traces/${report.id}`} ids={lines.slice(0, TO_READ).map((line) => line.id)} learning={plan.mixed ? undefined : { answers: chosen.answers, kind: chosen.kind }} /> : <Loading />}
      </Side>
    </>
  );
}

function Test({ report, plan, chosen, choose }: { report: TraceReport; plan: TracePlan; chosen: Chosen; choose: (change: Partial<Chosen>) => void }) {
  const { learn, aside, test } = plan.conversations;
  const out = total(plan.left_out) - (plan.left_out.rating ?? 0);
  const rows = isPublic(report);
  const few = plan.labels_without_a_score;
  return (
    <>
      <Answer title={plan.refusal ? "The test can't be set aside yet" : `${plan.newest ? "The newest " : ""}${plural(test, rows ? "row" : "conversation")}${plan.newest ? "" : ", drawn once,"} are the test`}>
        {plan.refusal || "The model never sees them, and Saphira doesn't either. That is how you know if it works on new messages."}
      </Answer>
      <Share parts={[{ name: "To learn from", count: learn, kind: "learn", color: "--primary" }, { name: "Aside, to follow the training", count: aside, kind: "aside", color: "--mark-other" }, { name: "Too close to the test, or can't be used", count: out, kind: "out", color: "--line-control" }, { name: "Test", count: test, kind: "test", color: "--mark" }]} />
      <Duo>
        <Section title="How many for the test">
          <Choices label="How many for the test" value={String(chosen.test)} onChange={(amount) => choose({ test: Number(amount) })} options={[...report.test_sizes].reverse().map((amount) => ({ value: String(amount), label: count(amount), note: `Usually sees gaps of about ${gapSeen(amount)} points` }))} />
        </Section>
        <Section title="Where its answers come from">
          <Paragraph>{rows ? (plan.published ? `From the ${report.origin.test_split} part of the dataset, which its authors kept for tests.` : "From the dataset. Its authors kept no usable part for tests, so these rows were taken out of the others.") : "From your traces."} Some may be wrong, and a wrong one lowers every score. Nobody has checked them one by one here, and the studio can&apos;t correct them yet.</Paragraph>
          {few > 0 && <Note>{few} of the {plan.kinds.length} labels {few === 1 ? "has" : "have"} under five messages in this test. They count in the score, and share one line in its details.</Note>}
          {rows && <Note>A public test can be on the web pages that a model already read. Compare versions with each other, and not with scores published elsewhere.</Note>}
          {!rows && <Note>{plan.people_known ? "A person is on one side only: in the test, or in what is learned." : "These files don't say who wrote. The same person can be on both sides, which makes the score a little too good."}</Note>}
          {!rows && !plan.newest && <Note>Some conversations have no date, so the test is a fixed draw and not the newest ones.</Note>}
        </Section>
      </Duo>
    </>
  );
}

function Create({ report, plan, chosen, choose, name, setName, refused, goal, setGoal }: { report: TraceReport; plan: TracePlan; chosen: Chosen; choose: (change: Partial<Chosen>) => void; name: string; setName: (name: string) => void; refused: string; goal: string; setGoal: (goal: string) => void }) {
  const { learn, test } = plan.conversations;
  const back = hrefOf(report.id);
  const left = [!name.trim() && "its name", !goal.trim() && "its goal"].filter(Boolean).join(" and ");
  const rows = isPublic(report);
  const kinds = `${plan.kinds.slice(0, 6).join(", ")}${plan.kinds.length > 6 ? ` and ${plan.kinds.length - 6} more` : ""}`;
  return (
    <>
      <Answer title={plan.refusal ? "These choices can't make a use case yet" : left ? `Left to write: ${left}` : "Ready to create"}>{plan.refusal || "Nothing trains and nothing is paid when you create it."}</Answer>
      <Section title="">
        <Settings><Field label="Name" value={name} maxLength={MOST_NAME} placeholder="Order questions" onChange={(event) => setName(event.target.value)} /></Settings>
        {refused && <p className="refusal" role="alert">{refused}</p>}
        <Reading>
          <Area label="Goal, in one or two sentences" rows={2} value={goal} maxLength={MOST_PROMPT} placeholder="Turn a customer's message into the right call." onChange={(event) => setGoal(event.target.value)} />
          <Area label="Instructions the model gets each time" rows={4} value={chosen.system || plan.training_prompt} maxLength={MOST_PROMPT} onChange={(event) => choose({ system: event.target.value })} />
        </Reading>
        <Note>The instructions count in the {report.most_tokens} tokens of each example. Keep them short.</Note>
      </Section>
      <Made items={[
        { title: "Examples", text: `${plural(plan.answers.learn, "answer")} to learn, from ${plural(learn, rows ? "row" : "conversation")}, and ${plural(plan.answers.aside, "answer")} kept aside to follow the training.`, note: rows ? "You approve the examples before any training." : "The private details it found are masked, and it can miss a name. Read the examples: you approve them before any training.", action: <ButtonLink href={back("learn")}>Change</ButtonLink> },
        { title: "Test", text: `${plural(test, rows ? "row" : "conversation")} that the model never sees.`, note: `Their answers come from ${rows ? "the dataset" : "your traces"} and were not checked one by one.`, action: <ButtonLink href={back("test")}>Change</ButtonLink> },
        { title: "Score", text: RIGHT[plan.form], note: plan.form === "text" ? "A judge on this Mac reads each answer. It is free, and nothing is sent. Once this use case exists, add your own rules and check the judge on 20 answers." : `${plan.form_name}${kinds && `: ${kinds}`}. Code compares it with ${rows ? "the dataset" : "your traces"}, so it is instant and free.` },
        ...(rows ? [{ title: "Source", text: `${report.origin.id}, revision ${report.origin.revision!.slice(0, 7)}`, note: <LicenceLine licence={report.origin.licence!} />, action: <OutLink href={report.origin.link!}>Open its page</OutLink> }] : [{ title: "Privacy", text: "It trains on this Mac only. Claude never reads its messages, only this goal, the settings and the scores.", note: report.terms.map((terms) => terms.line).join(" ") }]),
      ]} />
    </>
  );
}

function Import({ report, reload }: { report: TraceReport; reload: () => Promise<void> }) {
  const query = useSearchParams();
  const router = useRouter();
  const { studio, choose: open, reload: refresh } = useStudio();
  const [chosen, choose] = useChosen(report, asKind(query.get("kind")));
  const { plan, error, behind } = usePlan(report, chosen);
  const naming = useNaming(report, query.get("name"));
  const { name, setName } = naming;
  const [written, setGoal] = useState(query.get("goal"));
  const goal = written ?? plan?.goal ?? "";
  const parts = isPublic(report) ? PARTS.filter((entry) => entry.value !== "private").map((entry) => (entry.value === "read" ? { ...entry, label: "Rows" } : entry)) : PARTS;
  const [failed, setFailed] = useState("");
  const [busy, setBusy] = useState(false);
  const files = useFiles(report.id, () => void reload());
  const asked = query.get("part") ?? "";
  const part = asked in NEXT || asked === "create" ? asked : "read";
  const made = studio?.projects.find((project) => project.id === report.project);
  const create = async () => {
    setBusy(true);
    setFailed("");
    const { rated, answers, test, kind } = chosen;
    try {
      const { project } = await post<{ project: string }>(`/traces/${report.id}/use-case`, { name, goal, training_prompt: chosen.system || plan!.training_prompt, rated, answers, test, kind });
      await refresh();
      open(project);
      router.push("/data/");
    } catch (problem) {
      setFailed(messageOf(problem));
      setBusy(false);
    }
  };
  const next = part === "read" && isPublic(report) ? NEXT.private! : NEXT[part];
  const stuck = report.groups.usable === 0 || ((part === "learn" || part === "test") && (!plan || plan.refusal !== ""));
  const waits = !plan && !error && <Loading />;
  return (
    <Page
      named
      title={part === "create" ? "New use case" : (part !== "read" && name.trim()) || (isPublic(report) ? "Dataset" : "Traces")}
      tabs={<Parts label="Parts" value={part} options={parts} hrefOf={hrefOf(report.id)} />}
      actions={<>
        {part === "read" && !made && !isPublic(report) && <AddFiles busy={files.reading} onFiles={files.add}>Add files</AddFiles>}
        {made ? <Button kind="main" onClick={() => { open(made.id); router.push("/data/"); }}>Open {made.name}</Button>
          : part === "private" ? <ButtonLink kind="main" href={hrefOfOwn(report.id)}>Back to the examples</ButtonLink>
          : next ? (stuck ? <Button kind="main" disabled>{next[1]}</Button> : <ButtonLink kind="main" href={hrefOf(report.id)(next[0])}>{next[1]}</ButtonLink>)
          : <Button kind="main" disabled={busy || behind || !plan || plan.refusal !== "" || naming.refused !== "" || !name.trim() || !goal.trim()} onClick={() => void create()}>{busy ? "Creating…" : "Create this use case"}</Button>}
      </>}
      notices={<>{files.message}{(error || failed) && <Notice tone="error">{error || failed}</Notice>}{made && <Notice tone="quiet">This import already made the use case {made.name}. What you change here doesn&apos;t change it.</Notice>}</>}
    >
      {part === "read" && <Read report={report} naming={!made && <Naming naming={naming} />} />}
      {part === "private" && <Private report={report} reload={reload} />}
      {part === "learn" && (plan ? <Learn report={report} plan={plan} chosen={chosen} choose={choose} /> : waits)}
      {part === "test" && (plan ? <Test report={report} plan={plan} chosen={chosen} choose={choose} /> : waits)}
      {part === "create" && (plan ? <Create report={report} plan={plan} chosen={chosen} choose={choose} name={name} setName={setName} refused={naming.refused} goal={goal} setGoal={setGoal} /> : waits)}
    </Page>
  );
}

function OneImport({ id }: { id: string }) {
  const { data, error, reload } = useLoaded<TraceReport>(`/traces/${id}`);
  if (!data) return <Page title="Traces">{error ? <Notice tone="error" action={<ButtonLink href="/traces/">See the imports</ButtonLink>}>{error}</Notice> : <Loading />}</Page>;
  return <Import report={data} reload={reload} />;
}

function Imports() {
  const router = useRouter();
  const { studio } = useStudio();
  const { data, error, reload } = useLoaded<Traces>("/traces");
  const [failed, setFailed] = useState("");
  const files = useFiles(undefined, (report) => router.push(hrefOfOwn(report.id)));
  const add = <AddFiles look="main" busy={files.reading} onFiles={files.add}>Choose files</AddFiles>;
  const drop = async (id: string) => {
    setFailed("");
    try {
      await remove(`/traces/${id}`);
      await reload();
    } catch (problem) {
      setFailed(messageOf(problem));
    }
  };
  if (!data) return <Page title="Traces">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  const { imports, can_read: formats } = data;
  const nameOf = (id: string) => studio?.projects.find((project) => project.id === id)?.name ?? "";
  return (
    <Page title="Traces" actions={imports.length > 0 && add} notices={<>{files.message}{failed && <Notice tone="error">{failed}</Notice>}</>}>
      {imports.length === 0 ? <Empty title="Teach a model from real conversations" action={add}>Choose files, or drop them here. I can read {formats}. They stay on this Mac. The names and contact details it finds are masked, and it can miss some.</Empty> : (
        <>
          <Answer title={plural(imports.length, "import")}>To add one, choose files or drop them here. I can read {formats}.</Answer>
          <Section title="">
            <Table label="Imports" pick least={760} columns={[{ label: "Files or dataset" }, { label: "Conversations", width: 128, end: true }, { label: "Use case", width: 200 }, { label: "Date", width: 112, end: true }, { label: "", name: "Actions", width: 88 }]}>
              {imports.map((entry) => (
                <Row key={entry.id}>
                  <PickCell href={hrefOfOwn(entry.id)}>{entry.files.map((file) => file.name).join(", ")}</PickCell>
                  <Cell end num>{count(entry.files.reduce((sum, file) => sum + file.conversations, 0))}</Cell>
                  <Cell tone="quiet">{nameOf(entry.project) || "Not made yet"}</Cell>
                  <Cell end num>{date(entry.created_at)}</Cell>
                  <Cell><span className="row-actions"><DeleteImport onDelete={() => void drop(entry.id)} /></span></Cell>
                </Row>
              ))}
            </Table>
          </Section>
        </>
      )}
    </Page>
  );
}

function FromQuery() {
  const id = useSearchParams().get("import");
  const { studio, error } = useStudio();
  if (!studio) return <Page title="Traces">{!error && <Loading />}</Page>;
  return id ? <OneImport key={id} id={id} /> : <Imports />;
}

export default function TracesPage() {
  return <Suspense><FromQuery /></Suspense>;
}
