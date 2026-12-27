"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";
import { hrefOfOwn } from "@/components/pairs";
import { AddFiles, Made, useFiles } from "@/components/traces";
import { Answer, Area, Beside, Button, ButtonLink, Cell, Field, Kinds, Loading, LongField, NoRow, Note, Notice, Picker, Progress, Reading, Row, Section, Settings, Split, Table } from "@/components/kit";
import { AskBox, Facts, fullOf, Steps } from "@/components/saphira";
import { Squirrel } from "@/components/squirrel";
import { messageOf, post } from "@/lib/api";
import { type Desk, hrefOf, inWords, readable } from "@/lib/drafts";
import { count, plural, upper, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import { useTalk } from "@/lib/talk";
import type { Draft, DraftPart } from "@/lib/types";

const EXAMPLE = "Sort customer emails by reason, in French and English";
const AMOUNTS: Record<DraftPart, number[]> = { examples: [50, 100, 200, 500, 1_000], test: [50, 100, 150, 300] };
export const USUAL: Record<DraftPart, number> = { examples: 500, test: 150 };
const LEAST: Record<DraftPart, number> = { examples: 20, test: 20 };
const FEW_ANSWERS = 10;
const LABEL_WIDTH = { least: 184, most: 360, letter: 8, edges: 60 };

/** The sentence, sent to Claude by a click that shows its highest price. `again` replaces a proposal. */
export function SentenceBox({ start = "", again, label = EXAMPLE, button = "Continue", note, focus }: { start?: string; again?: string; label?: string; button?: string; note?: string; focus?: boolean }) {
  const { studio, off } = useStudio();
  const { model, cost, full } = useTalk();
  const router = useRouter();
  const [sentence, setSentence] = useState(start);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const files = useFiles(undefined, (report) => router.push(hrefOfOwn(report.id)));
  if (!studio) return null;
  const send = async () => {
    setBusy(true);
    setError("");
    try {
      const { id } = await post<Draft>("/drafts", { sentence, model, max_usd: cost, again: again ?? null });
      if (again) window.location.reload(); else router.push(hrefOf(id));
    } catch (problem) {
      setError(messageOf(problem));
      setBusy(false);
    }
  };
  return (
    <div className="composer" data-still={again ? true : undefined}>
      {files.message}
      <AskBox
        name="Describe a use case" label={label} button={button} value={sentence} onChange={setSentence} onSubmit={() => void send()} working={false} onStop={() => {}} ready={!full && !off && !busy}
        refusal={error || (full ? fullOf(studio.claude) : "")} cost={cost} focus={focus} files={!again && <AddFiles look="plain" busy={files.reading || off} onFiles={files.add}>Add files</AddFiles>}
      />
      <p className="ledger centred">{note ?? (studio.writer === "claude" ? `Your sentence goes to Anthropic when you press ${button}` : "Simulated: nothing is sent")}</p>
    </div>
  );
}

function Proposed({ draft, act }: { draft: Draft; act: Desk["act"] }) {
  const { studio } = useStudio();
  const proposal = draft.proposal!;
  const { doubtful, kind, answers: list, pairs } = proposal;
  const place = doubtful.pair - 1;
  const [answers, setAnswers] = useState(() => pairs.map((pair, index) => (index === place ? "" : pair.answer)));
  const [busy, setBusy] = useState(false);
  const choose = (index: number, value: string) => setAnswers(answers.map((answer, at) => (at === index ? value : answer)));
  const left = answers.filter((answer) => !answer.trim()).length;
  const labels = kind === "labels";
  const widest = Math.min(LABEL_WIDTH.most, Math.max(LABEL_WIDTH.least, LABEL_WIDTH.edges + LABEL_WIDTH.letter * Math.max(...list.map((name) => name.length))));
  const likely = [pairs[place]!.answer, doubtful.other];
  const optionsOf = (index: number) => (!labels ? likely : index === place ? [...likely, ...list.filter((name) => !likely.includes(name))] : list).map((value) => ({ value, label: readable(value) }));
  const open = async () => { setBusy(true); if (!(await act("open", { answers }))) setBusy(false); };
  const price = (part: DraftPart) => (studio?.writer === "claude" ? `, up to ${usd(writingCost(studio, draft.model, USUAL[part]))}` : "");
  return (
    <>
      <p className="lead">{labels ? `Your model would answer with one of ${inWords(list.length)} labels. Are these ${inWords(pairs.length)} right?` : `Your model would make one of ${inWords(list.length)} calls. Are these ${inWords(pairs.length)} right?`}</p>
      <Table label="Messages and their answers" trial least={0} columns={[{ label: "Message" }, { label: "Answer", width: labels ? widest : "54%" }]}>
        {pairs.map((pair, index) => (
          <Row key={pair.message} open={!answers[index]}>
            <Cell>{pair.message}</Cell>
            <Cell>{labels || index === place ? (
              <Picker label={`Answer to message ${index + 1}`} value={answers[index]!} onChange={(value) => choose(index, value)} options={[...(answers[index] ? [] : [{ value: "", label: "Choose" }]), ...optionsOf(index)]} />
            ) : <LongField aria-label={`Answer to message ${index + 1}`} value={answers[index]!} spellCheck={false} onChange={(event) => choose(index, event.target.value)} />}</Cell>
          </Row>
        ))}
      </Table>
      <p aria-live="polite">{answers[place] ? <><b>Noted:</b> when a message {doubtful.case.replace(/\.$/, "")}, the answer is {readable(answers[place])}. This rule covers messages like this one only. You can reword it on the next page, before Claude writes with it.</> : <><b>One is for you to decide.</b> {doubtful.why} Your choice becomes a rule for messages like it.</>}</p>
      <Facts rows={[
        ...(labels ? [{ title: "Labels", value: "", text: `${list.join(", ")}. You can change them, and what each one means, on the next page.` }] : []),
        { title: "Examples", value: "", text: `Claude writes ${USUAL.examples} like these${price("examples")}. You read them before training.` },
        { title: "Test", value: "", text: `Claude writes ${USUAL.test} others${price("test")}. You read them too. Real messages may score lower.` },
        { title: "Score", value: "", text: `Code compares the ${labels ? "labels" : "calls"}. No judge.` },
      ]} />
      <div className="buttons"><Button kind="main" disabled={left > 0 || busy} onClick={() => void open()}>Open this use case</Button><span className="quiet">{left === 0 ? "Opening it is free. Nothing else is written yet" : `${upper(inWords(left))} ${left === 1 ? "answer" : "answers"} left to choose`}</span></div>
      {list.length <= FEW_ANSWERS && <p className="quiet">{upper(inWords(list.length))} {labels ? "labels" : "calls"} can be easy enough for a prompt. The first run also scores the best prompt, so you will see whether training is worth it.</p>}
    </>
  );
}

const TOLD: Partial<Record<Draft["state"], string>> = { failed: "Claude gave no proposal.", stopped: "You stopped Claude." };
/** Saphira's answer to a sentence, in each of its states. */
export function Exchange({ desk }: { desk: Desk }) {
  const { studio } = useStudio();
  const draft = desk.draft!;
  const { state, proposal } = draft;
  const thinking = state === "proposing";
  const real = studio?.writer === "claude";
  const step = { title: thinking ? "Writing six messages to check with you" : "Read your sentence", place: real ? "claude" as const : "mac" as const, seconds: draft.seconds, cost_usd: draft.cost_usd };
  return (
    <div className="exchange">
      <p className="you">{draft.sentence}</p>
      <section className="her" aria-label="Saphira" aria-live="polite">
        <Squirrel size={24} state={thinking ? "thinking" : "done"} />
        <div>
          <Steps looked={thinking ? [] : [step]} open={thinking} />
          {thinking && <p className="quiet">Writing six messages to check with you.{real ? " Your sentence went to Anthropic." : ""}</p>}
          {thinking && <div className="buttons"><Button onClick={() => void desk.act("stop")}>Stop</Button></div>}
          {TOLD[state] && <><p className="lead">{TOLD[state]}</p><p>{state === "failed" && `${draft.error}${/[.!?]$/.test(draft.error) ? "" : "."} `}{draft.cost_usd > 0 ? `It counts for ${usd(draft.cost_usd)}.` : "Nothing was paid."} Nothing was created, and your sentence is kept below.</p></>}
          {state === "free" && proposal && (
            <>
              <p className="lead">{proposal.missing ? `I can't learn ${proposal.missing} from a sentence.` : "I can't write free answers from a sentence."}</p>
              <p>{proposal.missing ? "Claude would write the answers its own way, and your model would copy that. " : ""}A free answer is learned from real ones: <Link href="/dataset/">choose a dataset</Link> or add your past conversations, and a judge on this Mac scores it with your rules. From a sentence alone, ask for one label from a list, or for one call with its values.</p>
            </>
          )}
          {state === "proposed" && <Proposed key={draft.created_at} draft={draft} act={desk.act} />}
          {desk.error && <p className="refusal" role="alert">{desk.error}</p>}
        </div>
      </section>
    </div>
  );
}

export const writingCost = (studio: { limits: { examples_per_call: number; claude_write_usd: Record<string, number> } }, model: string, amount: number) => Math.ceil(amount / studio.limits.examples_per_call) * studio.limits.claude_write_usd[model]!;

/** How many to write, the most it costs, and the click that starts it. While Claude writes, the way to stop. */
function Write({ part, desk, main }: { part: DraftPart; desk: Desk; main: boolean }) {
  const { studio } = useStudio();
  const { model } = useTalk();
  const draft = desk.draft!;
  const held = part === "test" ? draft.test.length : draft.examples;
  const room = draft.most[part] - held;
  const amounts = AMOUNTS[part].filter((amount) => amount <= room);
  const [wanted, setWanted] = useState(held > 0 ? AMOUNTS[part][0]! : USUAL[part]);
  if (!studio || amounts.length === 0) return null;
  if (draft.job === part) return <Button onClick={() => void desk.act("stop")}>Stop</Button>;
  const amount = amounts.includes(wanted) ? wanted : amounts.at(-1)!;
  const real = studio.writer === "claude";
  const cost = real ? writingCost(studio, model, amount) : 0;
  const can = !real || cost <= studio.claude.left_usd + 1e-9;
  return (
    <div className="writing">
      <Beside>
        <Picker label={part === "test" ? "Test messages to write" : "Examples to write"} value={String(amount)} onChange={(value) => setWanted(Number(value))} options={amounts.map((value) => ({ value: String(value), label: count(value) }))} />
        <Button kind={main ? "main" : undefined} disabled={draft.job !== "" || !can} onClick={() => void desk.act("write", { part, count: amount, model, max_usd: cost })}>{held > 0 ? "Write more" : "Write them"}</Button>
      </Beside>
      <span className="quiet small num">{!real ? "Simulated" : can ? `Up to ${usd(cost)}` : studio.claude.closed || `Up to ${usd(cost)}, and ${usd(studio.claude.left_usd)} is left`}</span>
    </div>
  );
}

function leftOut(draft: Draft, part: DraftPart): string {
  const reasons = Object.entries(draft.left_out[part] ?? {});
  const total = reasons.reduce((sum, [, amount]) => sum + amount, 0);
  return total === 0 ? "" : ` ${count(total)} left out: ${reasons.map(([why, amount]) => (reasons.length > 1 ? `${amount} ${why}` : why)).join(", ")}.`;
}

export const isTaken = (draft: Draft, projects: { name: string }[]) => projects.some((entry) => entry.name.toLowerCase() === draft.proposal!.name.toLowerCase());
function title(draft: Draft, taken: boolean): string {
  const left = [taken && "another name", draft.examples < LEAST.examples && "the examples", draft.test.length < LEAST.test ? "the test" : !draft.test_read && "reading the test"].filter(Boolean);
  if (draft.job) return `Claude is writing the ${draft.job}`;
  if (left.length === 0) return "Ready to create";
  return `${upper(inWords(left.length))} ${left.length === 1 ? "thing" : "things"} left: ${left.length > 2 ? `${left.slice(0, -1).join(", ")} and ${left.at(-1)}` : left.join(" and ")}`;
}
export const isReady = (draft: Draft, taken: boolean) => !draft.job && title(draft, taken) === "Ready to create";

/** The use case before it exists: what is agreed, and what is left to write or to read. */
export function Parts({ desk }: { desk: Desk }) {
  const { studio } = useStudio();
  const draft = desk.draft!;
  const proposal = draft.proposal!;
  const labels = proposal.kind === "labels";
  const real = studio?.writer === "claude";
  const writing = (part: DraftPart, held: number) => draft.job === part && <Progress label={`Messages written, ${held}`} done={held / Math.max(1, held + draft.wanted)} />;
  const taken = studio !== null && isTaken(draft, studio.projects);
  const own = draft.test.filter((row) => row.by === "you").length;
  const test = draft.test.length;
  return (
    <>
      {draft.error && <Notice tone="error">{draft.error}. What was already written is kept.</Notice>}
      <Answer title={title(draft, taken)}>Creating it trains nothing and costs nothing.</Answer>
      <Made items={[
        { title: "Goal", left: taken, text: taken ? `There is already a use case named ${proposal.name}. Give this one another name.` : proposal.goal, note: `${draft.rules.length > 0 ? `${draft.rules.join(" ")} ` : ""}${upper(labels ? "labels" : "calls")}: ${proposal.answers.join(", ")}.`, action: <ButtonLink href={hrefOf(draft.id, "goal")}>Edit</ButtonLink> },
        {
          title: "Examples", left: draft.examples < LEAST.examples,
          text: draft.job === "examples" ? <>{count(draft.examples)} written. You can leave this page.{writing("examples", draft.examples)}</> : draft.examples > 0 ? `${count(draft.examples)} written.${leftOut(draft, "examples")}` : "Claude writes them, then you read them.",
          note: draft.examples > 0 ? "You read and approve them before any training." : real ? "The goal, the rules and the six messages go to Anthropic." : undefined, action: <Write key={`e${draft.examples > 0}`} part="examples" desk={desk} main={draft.examples < LEAST.examples} />,
        },
        {
          title: "Test", left: test < LEAST.test || !draft.test_read,
          text: draft.job === "test" ? <>{count(test)} written. You can leave this page.{writing("test", test)}</> : test > 0 ? `${plural(test, "message")}${own > 0 ? `, ${own} of them yours` : ""}. ${draft.test_read ? "You read their answers." : "Read their answers: they decide every score."}${leftOut(draft, "test")}` : "Claude writes other messages, in situations that the examples never use. You read each one.",
          note: <>The same author writes both, so real messages may score lower. <Link className="link" href={hrefOf(draft.id, "test")}>Add real ones</Link> when you can.</>,
          action: <div className="writing">{test > 0 && <ButtonLink kind={draft.test_read || test < LEAST.test ? undefined : "main"} href={hrefOf(draft.id, "test")}>{draft.test_read ? "Open" : `Read the ${test}`}</ButtonLink>}{(test < LEAST.test || draft.job === "test") && <Write key={`t${test > 0}`} part="test" desk={desk} main={draft.examples >= LEAST.examples} />}</div>,
        },
        { title: "Score", text: labels ? "The label must be exactly the right one." : "The call must be the right one, with every value right.", note: "Code compares them. Instant and free." },
      ]} />
      {draft.latest.length > 0 && (
        <Section title="Last examples written">
          <Table label="Last examples written" least={480} columns={[{ label: "Message" }, { label: "Answer", width: labels ? 200 : "44%" }]}>
            {draft.latest.toReversed().map((row) => <Row key={row.id}><Cell tip={row.message}>{row.message}</Cell><Cell tip={readable(row.answer)}>{readable(row.answer)}</Cell></Row>)}
          </Table>
        </Section>
      )}
    </>
  );
}

const toLines = (entries: { name: string; means: string }[]) => entries.map((entry) => `${entry.name}: ${entry.means}`).join("\n");
const fromLines = (text: string) => text.split("\n").filter((line) => line.trim()).map((line) => { const [name = "", ...rest] = line.split(":"); return { name: name.trim(), means: rest.join(":").trim() }; });
export function Words({ desk, formId, onSaved }: { desk: Desk; formId: string; onSaved: () => void }) {
  const { proposal, rules, examples, test } = desk.draft!;
  const [name, setName] = useState(proposal!.name);
  const [goal, setGoal] = useState(proposal!.goal);
  const [rule, setRule] = useState(rules.join("\n"));
  const [labels, setLabels] = useState(toLines(proposal!.labels));
  const save = async () => { if (await desk.act("words", { name, goal, rules: rule.split("\n"), labels: proposal!.kind === "labels" ? fromLines(labels) : null })) onSaved(); };
  return (
    <form id={formId} onSubmit={(event) => { event.preventDefault(); void save(); }}>
      <Answer title="Say it your way">Claude follows these words to write the messages, and the best prompt starts with them.</Answer>
      <Section title="">
        <Settings><Field label="Name" value={name} maxLength={40} required onChange={(event) => setName(event.target.value)} /></Settings>
        <Reading>
          <Area label="Goal, in one sentence" rows={2} value={goal} maxLength={300} required onChange={(event) => setGoal(event.target.value)} />
          <Area label="Rules, one per line" rows={4} value={rule} onChange={(event) => setRule(event.target.value)} />
          {proposal!.kind === "labels" && <Area label="Labels, one per line, with what each one means" rows={Math.min(12, proposal!.labels.length + 1)} value={labels} onChange={(event) => setLabels(event.target.value)} />}
        </Reading>
        {(examples > 0 || test.length > 0) && <Note>The messages already written don&apos;t change. If a rule or a label does, you read the test again.</Note>}
      </Section>
    </form>
  );
}

const UNANSWERED = "unanswered";
/** Every message of the test with its answer, to correct or take out. By answer, a wrong one stands out. */
export function TestReading({ desk }: { desk: Desk }) {
  const { id, proposal, rules, test } = desk.draft!;
  const labels = proposal!.kind === "labels";
  const [only, setOnly] = useState("");
  const [text, setText] = useState("");
  const open = test.filter((row) => !row.answer).length;
  const amounts = useMemo(() => Object.groupBy(test, (row) => row.topic || UNANSWERED), [test]);
  const kinds = [{ value: "", label: "All", count: count(test.length) }, ...(open > 0 ? [{ value: UNANSWERED, label: "Without an answer", count: count(open) }] : []), ...proposal!.answers.filter((name) => amounts[name]).map((name) => ({ value: name, label: name, count: count(amounts[name]!.length) }))];
  const kind = kinds.some((entry) => entry.value === only) ? only : "";
  const rows = kind ? amounts[kind]! : test;
  const means = proposal!.labels.find((label) => label.name === kind)?.means;
  const add = async () => { if (await desk.act("test/own", { text })) { setText(""); setOnly(UNANSWERED); } };
  return (
    <>
      <Answer title={test.length === 0 ? "Add messages that people really wrote" : open > 0 ? `${plural(open, "message")} without an answer` : `Are these ${count(test.length)} answers right?`}>A wrong answer here lowers every score. Correct it, or take the message out. The model never learns from them.{(means || rules.length > 0) && <><br />{means && `${upper(kind)}: ${means.replace(/\.$/, "")}. `}{rules.join(" ")} <Link className="link" href={hrefOf(id, "goal")}>Edit</Link></>}</Answer>
      {test.length > 0 && (
        <Split>
          <Kinds label="Answers" value={kind} options={kinds} onChange={setOnly} />
          <Table label="Test messages" trial least={0} columns={[{ label: "Message" }, { label: "Answer", width: labels ? 196 : "44%" }, { label: "", name: "Take out", width: 104 }]}>
            {rows.map((row) => (
              <Row key={row.id} open={!row.answer}>
                <Cell>{row.message}{row.by === "you" && <span className="side-note">yours</span>}</Cell>
                <Cell>{labels ? <Picker label={`Answer to: ${row.message}`} value={row.answer} onChange={(answer) => void desk.act("test", { row: row.id, answer })} options={[...(row.answer ? [] : [{ value: "", label: "Choose" }]), ...proposal!.answers.map((value) => ({ value, label: value }))]} />
                  : <Call key={row.answer} value={row.answer} label={`Answer to: ${row.message}`} onSave={(answer) => void desk.act("test", { row: row.id, answer })} />}</Cell>
                <Cell><span className="row-actions"><button type="button" onClick={() => void desk.act("test", { row: row.id, answer: null })}>Take out</button></span></Cell>
              </Row>
            ))}
            {rows.length === 0 && <NoRow span={3}>No message here.</NoRow>}
          </Table>
        </Split>
      )}
      <Section title={test.length > 0 ? "Add real messages" : ""}>
        <Reading><Area label="One per line" rows={4} value={text} placeholder={proposal!.pairs[0]?.message} onChange={(event) => setText(event.target.value)} /></Reading>
        <div className="buttons"><Button disabled={!text.trim()} onClick={() => void add()}>Add to the test</Button></div>
        <Note>They never go to Anthropic or to Modal: the tests are scored on this Mac.</Note>
      </Section>
    </>
  );
}

function Call({ value, label, onSave }: { value: string; label: string; onSave: (answer: string) => void }) {
  const [text, setText] = useState(value);
  const save = () => { if (text.trim() && text !== value) onSave(text); };
  return <LongField aria-label={label} value={text} spellCheck={false} placeholder={'{"tool": "", "arguments": {}}'} onChange={(event) => setText(event.target.value)} onBlur={save} onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); event.currentTarget.blur(); } }} />;
}

export const Opening = ({ error }: { error: string }) => (error ? <Notice tone="error" action={<ButtonLink href="/start/">New use case</ButtonLink>}>{error}</Notice> : <Loading />);
