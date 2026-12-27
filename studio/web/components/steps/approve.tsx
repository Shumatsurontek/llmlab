"use client";

import { useSearchParams } from "next/navigation";
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Answer, Bar, Button, Cell, ExampleCells, Key, Kinds, Loading, More, NoRow, Note, Notice, PlainField, Row, Search, Split, Switch, Table, TextButton, WholeExample, WideOnly } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { get, messageOf, patch, post } from "@/lib/api";
import { byDoubt, doubtOf, DOUBTS, type Doubt } from "@/lib/doubts";
import { count, plural } from "@/lib/format";
import { useTopics } from "@/lib/studio-context";
import { useCase } from "@/lib/use-case";
import type { Example } from "@/lib/types";

const FIRST_ROWS = 5;
const PAGE = 100;
const IMPORTED = ["games", "traces", "dataset"];
const VIEWS = { ready: "To read", problem: "Doubtful", approved: "Kept", rejected: "Left out" };
type View = keyof typeof VIEWS;
type Change = { question?: string; answer?: string; status?: Example["status"] };

/** Once a run is approved, its own doubtful examples are left out, but they can still be corrected for the next version. */
const viewOf = (example: Example, batch: string | null): View => {
  if (example.status === "pending") return example.problems.length > 0 ? "problem" : "ready";
  return example.status === "rejected" && example.problems.length > 0 && (IMPORTED.includes(example.source) || example.batch_id === batch) ? "problem" : example.status;
};

function EditRow({ example, onSave, onCancel }: { example: Example; onSave: (change: Change) => void; onCancel: () => void }) {
  const [question, setQuestion] = useState(example.question);
  const [answer, setAnswer] = useState(example.answer);
  return (
    <tr>
      <td colSpan={4}>
        <form className="edit" onSubmit={(event) => { event.preventDefault(); onSave({ question, answer }); }} onKeyDown={(event) => event.key === "Escape" && onCancel()}>
          <PlainField aria-label="Message" autoFocus value={question} onChange={(event) => setQuestion(event.target.value)} />
          <PlainField aria-label="Answer" value={answer} onChange={(event) => setAnswer(event.target.value)} />
          <Button type="submit">Save</Button>
          <Button onClick={onCancel}>Cancel</Button>
        </form>
      </td>
    </tr>
  );
}

export function ApproveStep({ step, run, follow }: StepProps) {
  const { project, writer, id } = run.pipeline!;
  const labels = useTopics();
  const { short } = useCase();
  const [examples, setExamples] = useState<Example[] | null>(null);
  const waiting = step.status === "waiting";
  const batch = waiting ? null : `${id}-${step.loop}`;
  const first: View = useSearchParams().get("view") === "doubtful" ? "problem" : waiting ? "ready" : "approved";
  const [view, setView] = useState<View>(first);
  const [doubt, setDoubt] = useState<Doubt | "">("");
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(PAGE);
  const [active, setActive] = useState(0);
  const [opened, setOpened] = useState(false);
  const [editing, setEditing] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [whole, setWhole] = useState<number | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);

  const load = useCallback(async () => {
    try {
      setExamples((await get<{ examples: Example[] }>(`/projects/${project}/examples?writer=${writer}`)).examples);
    } catch (problem) {
      setError(messageOf(problem));
    }
  }, [project, writer]);
  useEffect(() => void load(), [load, step.status]);
  useEffect(() => setView(first), [first]);
  const open = waiting || view === "problem" || view === "ready";
  const reading = opened || !waiting || view === "problem";
  const acts = open && reading;

  const totals = useMemo(() => {
    const found: Record<View, number> = { ready: 0, problem: 0, approved: 0, rejected: 0 };
    for (const example of examples ?? []) found[viewOf(example, batch)] += 1;
    return found;
  }, [examples, batch]);
  const doubts = useMemo(() => (examples ?? []).filter((entry) => viewOf(entry, batch) === "problem").sort(byDoubt), [examples, batch]);
  const rows = useMemo(() => {
    const text = search.trim().toLowerCase();
    const from = view === "problem" ? doubts.filter((entry) => !doubt || doubtOf(entry)!.kind === doubt) : (examples ?? []).filter((entry) => viewOf(entry, batch) === view);
    return from.filter((entry) => (!text || `${entry.question} ${entry.answer} ${entry.topic}`.toLowerCase().includes(text)));
  }, [examples, batch, doubts, doubt, view, search]);
  const current = Math.min(active, rows.length - 1);

  const change = useCallback(async (example: Example, body: Change) => {
    setError("");
    try {
      await patch(`/projects/${project}/examples/${example.id}`, { writer, question: body.question ?? null, answer: body.answer ?? null, status: body.status ?? null });
      setEditing(null);
      await load();
    } catch (problem) {
      setError(messageOf(problem));
    }
  }, [project, writer, load]);

  const move = useCallback((to: number) => {
    setActive(to);
    list.current?.querySelectorAll("tbody tr")[to]?.scrollIntoView({ block: "nearest" });
  }, []);
  useEffect(() => {
    if (!acts) return;
    const press = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (target.closest("input, textarea, select, [role=alertdialog]") || event.metaKey || event.ctrlKey || event.altKey) return;
      const example = rows[current];
      if (event.key === "j") move(Math.min(rows.length - 1, current + 1));
      else if (event.key === "k") move(Math.max(0, current - 1));
      else if (example && event.key === "a" && example.problems.length === 0) void change(example, { status: "approved" });
      else if (example && event.key === "x") void change(example, { status: "rejected" });
      else if (example && event.key === "e" && !example.learned?.length) setEditing(example.id);
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  }, [rows, current, acts, change, move]);

  const approve = async () => {
    setBusy(true);
    setError("");
    try {
      await post(`/pipelines/${id}/approve`, { by: "checks" });
      follow();
    } catch (problem) {
      setError(messageOf(problem));
    }
    setBusy(false);
  };
  const show = (name: View) => {
    setOpened(true);
    setView(name);
    setDoubt("");
    setLimit(PAGE);
    setActive(0);
  };
  const read = () => {
    show(totals.ready > 0 ? "ready" : "approved");
    list.current?.focus({ preventScroll: true });
  };
  const bring = async (chosen: File | undefined) => {
    if (!chosen) return;
    setError("");
    try {
      await post(`/projects/${project}/import`, { text: await chosen.text() });
      await load();
    } catch (problem) {
      setError(messageOf(problem));
    }
    if (file.current) file.current.value = "";
  };

  const ready = totals.ready + totals.approved;
  const blocked = step.outputs.blocked as string | undefined;
  const byPerson = Number(step.outputs.approved_by_person ?? 0);
  const all = Number(step.outputs.train ?? 0) + Number(step.outputs.validation ?? 0);
  const doubtful = view === "problem" && totals.problem > 0;
  const title = doubtful ? `${count(totals.problem)} doubtful ${totals.problem === 1 ? "example" : "examples"} ${waiting ? (totals.problem === 1 ? "stays" : "stay") : "stayed"} out` : waiting ? `${count(ready)} examples are ready for training` : all > 0 ? `${count(all)} examples used` : step.status === "running" ? "Preparing the examples" : "Nothing to approve yet";
  const editable = !(examples ?? []).some((entry) => entry.learned?.length);
  const text = doubtful ? !editable ? "Whole conversations can't be edited. These don't train anything." : `Fix the ones you want to keep. ${waiting ? `The other ${count(ready)} are ready, and nothing trains before you approve them.` : "This run does not use them: the next one asks you to approve what you fix."}` : waiting
    ? `${totals.problem > 0 ? `${count(totals.problem)} doubtful ${totals.problem === 1 ? "one stays" : "ones stay"} out. ` : ""}${totals.problem > 0 ? "The others" : ready === 1 ? "It" : "They"} passed the automatic checks. Approving here doesn't say that you read them.`
    : all > 0 ? (byPerson === 0 ? "Checked automatically. No person has read them." : `${count(byPerson)} of them approved by a person.`) : "The examples come here once they are written and checked.";
  const views = (Object.keys(VIEWS) as View[]).filter((name) => totals[name] > 0 || name === view);
  const table = (
    <Table label="Examples" pick={reading} columns={view === "problem" ? [{ label: "Message", width: "33%" }, { label: "Answer", width: short ? 112 : "34%" }, { label: "Problem" }, { label: "", name: "Actions", width: 132 }] : [{ label: "Message" }, { label: "Answer", width: short ? 148 : "38%" }, { label: "Type", width: short ? 248 : 120 }, { label: "", name: "Actions", width: open ? 200 : 24 }]}>
      {rows.slice(0, reading ? limit : FIRST_ROWS).map((example, index) => {
        if (editing === example.id) return <EditRow key={example.id} example={example} onSave={(body) => void change(example, body)} onCancel={() => setEditing(null)} />;
        const why = view === "problem" ? doubtOf(example) : null;
        return (
          <Fragment key={example.id}>
          <Row selected={acts && index === current} open={whole === example.id} onPoint={() => setActive(index)}>
            <ExampleCells onOpen={() => setWhole(whole === example.id ? null : example.id)} history={example.history} learned={example.learned} speaker={example.speaker} answer={example.answer}>{example.question}</ExampleCells>
            <Cell tone="quiet" tip={why?.all ?? example.topic}>{why?.reason ?? labels[example.topic] ?? example.topic}</Cell>
            <Cell>
              {acts && (
                <span className="row-actions">
                  {!example.learned?.length && <button type="button" onClick={() => setEditing(example.id)}>Edit</button>}
                  {example.status !== "rejected" && <button type="button" onClick={() => void change(example, { status: "rejected" })}>Leave out</button>}
                  {(example.status !== "approved" || example.approved_by === "checks") && example.problems.length === 0 && <button type="button" onClick={() => void change(example, { status: "approved" })}>Approve</button>}
                </span>
              )}
            </Cell>
          </Row>
          {whole === example.id && <tr className="whole"><td colSpan={4}><WholeExample history={example.history} learned={example.learned} speaker={example.speaker} answer={example.answer}>{example.question}</WholeExample></td></tr>}
          </Fragment>
        );
      })}
      {rows.length === 0 && <NoRow span={4}>{search ? "Nothing matches this search." : "None here."}</NoRow>}
    </Table>
  );
  return (
    <StepPage
      alone={waiting}
      actions={waiting && (
        <>
          {ready > 0 && !opened && <TextButton onClick={read}>Read them first</TextButton>}
          <Button kind="main" disabled={busy || ready === 0} onClick={() => void approve()}>{ready === 0 ? "Approve" : `Approve ${plural(ready, "example")}`}</Button>
        </>
      )}
    >
      {error && <Notice tone="error">{error}</Notice>}
      {blocked && waiting && <Notice tone="error">{blocked}</Notice>}
      <Answer title={title}>{text}</Answer>
      {examples === null && !error ? <Loading /> : (
        <section className="section" ref={list} tabIndex={-1} aria-label="Examples">
          {(reading || views.length > 1) && <Bar>
            {reading && <Search aria-label="Search the examples" placeholder="Search" value={search} onChange={(event) => { setSearch(event.target.value); setLimit(PAGE); }} />}
            {reading && waiting && writer === "claude" && (
              <>
                <input ref={file} type="file" accept=".jsonl,.csv,.json,.txt" hidden aria-label="File of examples" onChange={(event) => void bring(event.target.files?.[0])} />
                <Button onClick={() => file.current?.click()}>Import a file</Button>
              </>
            )}
            <Switch label="Examples" value={view} onChange={(name) => show(name as View)} options={views.map((name) => ({ value: name, label: `${count(totals[name])} ${VIEWS[name].toLowerCase()}` }))} />
          </Bar>}
          {acts && view !== "problem" && <WideOnly><Note><Key>J</Key> <Key>K</Key> move, <Key>A</Key> approve, <Key>X</Key> leave out{editable && <>, <Key>E</Key> edit</>}</Note></WideOnly>}
          {view === "problem" ? (
            <Split>
              <Kinds label="Problem" value={doubt} onChange={(name) => { setDoubt(name as Doubt | ""); setActive(0); setLimit(PAGE); }} options={[{ value: "", label: "All problems", count: count(doubts.length) }, ...(Object.keys(DOUBTS) as Doubt[]).flatMap((kind) => { const amount = doubts.filter((entry) => doubtOf(entry)!.kind === kind).length; return amount > 0 ? [{ value: kind, label: DOUBTS[kind], count: count(amount) }] : []; })]} />
              <div>{table}</div>
            </Split>
          ) : table}
          {open && view === "problem" && <WideOnly><Note><Key>J</Key> <Key>K</Key> move, <Key>X</Key> leave out{editable && <>, <Key>E</Key> edit</>}</Note></WideOnly>}
          {reading && rows.length > limit && <More onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, rows.length - limit)} more of {count(rows.length)}</More>}
        </section>
      )}
    </StepPage>
  );
}
