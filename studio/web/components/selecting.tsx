"use client";

import { useRef, useState } from "react";
import { Hills } from "@/components/hills";
import { Choices, Group, Groups, Picker, PlainButton, Tabs } from "@/components/kit";
import { Told } from "@/components/teaches";
import { count, memory, minutes, plural, settingValue, usd } from "@/lib/format";
import { FEW_ROWS, hillsOf, keptNow, leftOut, mixed, spaced, ticked, WHY } from "@/lib/selection";
import { useStudio } from "@/lib/studio-context";
import type { AdvisedTraining, DatasetParts, DatasetSelection, RowsKept, SelectedColumn, SelectedRow, TrainingPlace } from "@/lib/types";
import { useWidth } from "@/lib/use-width";

const LABEL_ROOM = 84;
const ROWS_SHOWN = 5;
const [KEPT, LEFT] = ["kept", "left"];
type Change = (next: RowsKept) => void;

/** The parts of a dataset side by side. One that can't be used stays there, with its reason. */
export const Subsets = ({ parts, value, onChange }: { parts: DatasetParts["parts"]; value: string; onChange: (part: string) => void }) => (
  <fieldset className="subsets" style={{ "--of": Math.min(parts.length, 4) } as React.CSSProperties}>
    <legend className="sr-only">Subset</legend>
    {parts.map((part) => (
      <label key={part.name} data-tip={part.name}>
        <input type="radio" className="radio" name="subset" checked={part.name === value} disabled={part.why !== "" && part.name !== value} onChange={() => onChange(part.name)} />
        <span><b>{spaced(part.label)}</b> <span className="num">{count(part.rows)}</span><small>{part.why || part.says}</small></span>
      </label>
    ))}
  </fieldset>
);

/** The line under the title: how many rows are kept, and why each of the others is not. */
export function KeptOf({ selection, rows }: { selection: DatasetSelection; rows: number }) {
  const { examples, read, whole, asks } = selection;
  if (asks) return <span className="care">Say which rows are good: only you know what “{spaced(asks)}” means.</span>;
  const out = leftOut(selection);
  return (
    <>
      <b className="num">{examples > 0 ? count(examples) : "None"} of {count(read)}</b> rows {whole ? "kept" : `kept among those read, of ${count(rows)}`}{out && `: ${out}`}.
      {examples > 0 && examples < FEW_ROWS && <span className="care"> That is few to learn from.</span>}
    </>
  );
}

/** One hill for each value of the main column. Its dashed shape is what the dataset holds, and the painted one what is kept. */
export function Kept({ column, seed, only, onOnly, onTick }: { column: SelectedColumn; seed: number; only: string; onOnly: (value: string) => void; onTick: (value: string, on: boolean) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const values = hillsOf(column);
  const most = Math.max(1, ...values.map((value) => value.rows));
  const roomy = width === 0 || width / values.length >= LABEL_ROOM;
  const toggle = (name: string) => onOnly(name === only ? "" : name);
  const list = values.map(({ name, rows, now, kept }) => (
    <div key={name} className="domain" data-none={now === 0} data-on={name === only} style={{ "--whole": rows / most, "--share": now / rows } as React.CSSProperties}>
      <i aria-hidden />
      <input type="checkbox" className="check" checked={kept} aria-label={`Keep ${spaced(name)}`} onChange={(event) => onTick(name, event.target.checked)} />
      <button type="button" aria-pressed={name === only} data-tip={`See the rows of ${spaced(name)}`} onClick={() => toggle(name)}><b>{spaced(name)}</b><span className="num">{now > 0 ? `${count(now)} of ${count(rows)}` : `None of ${count(rows)}`}</span></button>
    </div>
  ));
  const [ticks, empty] = [values.filter((value) => value.kept).length, values.filter((value) => value.kept && value.now === 0).length];
  return (
    <section ref={box} className="answers-view kept-view" aria-label={`Rows kept for each ${spaced(column.name)}`}>
      <Hills values={values.map((value) => value.now)} whole={values.map((value) => value.rows)} names={values.map((value) => value.name)} seed={seed} at={values.findIndex((value) => value.name === only)} onPick={(place) => toggle(values[place]!.name)} />
      <div className="domains" data-roomy={roomy} style={{ "--of": values.length } as React.CSSProperties}>
        {roomy ? list : <Groups><Group title={titleOf(column.name)} value={`${ticks === values.length ? `All ${ticks}` : `${ticks} of ${values.length}`}${empty > 0 ? `, ${empty} empty` : ""}`} changed={ticks < values.length}>{list}</Group></Groups>}
      </div>
    </section>
  );
}

const titleOf = (name: string) => { const said = spaced(name); return said.charAt(0).toUpperCase() + said.slice(1); };
const [FENCE, MARKS] = [/^\s*```\w*\s*/, /\*\*|^#+ |```/gm];
/** Marks of code and of layout are noise in two lines. The opened row shows the text as it is. */
const brief = (text: string) => text.replace(FENCE, "").replace(MARKS, "").trim();

function Opened({ row, thoughts }: { row: SelectedRow; thoughts: boolean }) {
  const parts: [string, string, boolean][] = [["It reads", row.message, false], [thoughts ? "Reasoning" : "Reasoning, left out", row.thought, true], ["It answers", row.answer, false], ["Bad answer, not used", row.rejected, true]];
  return (
    <tr className="whole"><td colSpan={3}>
      <dl>{parts.filter(([, text]) => text).map(([name, text, quiet]) => <div key={name}><dt>{name}</dt><dd className={quiet ? "quiet" : undefined}>{text}</dd></div>)}</dl>
      <p className="quiet">{Object.entries(row.values).filter(([, value]) => value).map(([name, value]) => `${titleOf(name)}: ${spaced(value)}. `).join("")}The start of each text.</p>
    </td></tr>
  );
}

/** Some rows that are kept, and some that are not with the reason. A row opens to show more of its texts. */
export function SelectedRows({ selection, only, onEvery, onAlone }: { selection: DatasetSelection; only: string; onEvery: () => void; onAlone: () => void }) {
  const [side, setSide] = useState(KEPT);
  const [turn, setTurn] = useState(0);
  const [open, setOpen] = useState("");
  const main = selection.columns.find((column) => column.name === selection.main);
  const here = main && only ? hillsOf(main).find((value) => value.name === only) : undefined;
  const [kept, every] = here ? [here.now, here.rows] : [selection.examples, selection.read];
  const move = (next: string) => { setSide(next); setTurn(0); setOpen(""); };
  const rows = mixed(selection.rows, selection.main).filter((row) => (side === KEPT) === (row.kind === "") && (!only || row.values[selection.main] === only));
  const pages = Math.max(1, Math.ceil(rows.length / ROWS_SHOWN));
  const from = (turn % pages) * ROWS_SHOWN;
  const shown = rows.slice(from, from + ROWS_SHOWN);
  const thoughts = selection.thoughts?.kept ?? false;
  return (
    <section aria-label="Rows">
      <div className="rows-bar">
        <Tabs label="Rows" value={side} onChange={move} options={[{ value: KEPT, label: `Kept ${count(kept)}` }, { value: LEFT, label: `Left out ${count(every - kept)}` }]} />
        {only && <span className="rows-of">{main && main.values.some((value) => value.kept !== (value.name === only)) && <PlainButton onClick={onAlone}>Keep only this one</PlainButton>}<PlainButton onClick={onEvery}>{spaced(only)} ×<span className="sr-only"> Show every row</span></PlainButton></span>}
      </div>
      {shown.length === 0 ? <p className="quiet none-here">{side === LEFT ? (every > kept ? "None of these can be shown." : "Nothing is left out.") : kept > 0 ? "None of these can be shown." : "No row is kept with these choices."}</p> : (
        <table className="table read-table token-table" data-free="true">
          <colgroup><col /><col /><col /></colgroup>
          <thead><tr><th>It reads</th><th>It answers</th><th className="end">Tokens</th></tr></thead>
          <tbody>
            {shown.flatMap((row) => [
              <tr key={row.id} data-open={open === row.id || undefined}>
                <td><button type="button" className="two-lines" aria-expanded={open === row.id} onClick={() => setOpen(open === row.id ? "" : row.id)}>{brief(row.message)}</button></td>
                <td><span className="two-lines">{thoughts && row.thought && <span className="quiet">{brief(row.thought)} </span>}{brief(row.answer)}</span></td>
                <td className="num end">{count(row.tokens)}{row.kind && <span className="care" data-tip={row.kind === "unusable" ? row.why : undefined}>{WHY[row.kind]}</span>}</td>
              </tr>,
              ...(open === row.id ? [<Opened key={`${row.id} open`} row={row} thoughts={thoughts} />] : []),
            ])}
          </tbody>
        </table>
      )}
      {pages > 1 && <p className="after"><PlainButton onClick={() => { setTurn(turn + 1); setOpen(""); }}>Other rows</PlainButton></p>}
    </section>
  );
}

const Ticks = ({ column, onTick }: { column: SelectedColumn; onTick: (value: string, on: boolean) => void }) => (
  <div className="choices" role="group" aria-label={titleOf(column.name)}>
    {column.values.map((value) => <label key={value.name}><input type="checkbox" className="check" checked={value.kept} onChange={(event) => onTick(value.name, event.target.checked)} /><span>{spaced(value.name) || "Empty"}</span><span className="num quiet">{value.examples > 0 ? count(value.examples) : "none"}</span></label>)}
  </div>
);

/** A column that seems to judge the rows, when its name doesn't say how. Nothing is ticked before the person answers. */
const Judged = ({ column, now, onChange }: { column: SelectedColumn; now: RowsKept; onChange: Change }) => (
  <Told name={titleOf(column.name)} care>
    <div className="choices" role="group" aria-label={`Good values of ${spaced(column.name)}`}>
      {column.values.map((value) => <label key={value.name}><input type="checkbox" className="check" checked={false} onChange={() => onChange({ ...now, keep: { ...now.keep, [column.name]: [value.name] } })} /><span>{spaced(value.name)}</span><span className="num quiet">{count(value.examples)}</span></label>)}
    </div>
    <PlainButton onClick={() => onChange({ ...now, keep: { ...now.keep, [column.name]: column.values.map((value) => value.name) } })}>Keep them all</PlainButton>
  </Told>
);

/** The choices, each shown only when it changes something. The count beside each one is what the person would keep with it. */
export function Picks({ selection, amounts, amount, own, notes, columns: chosen, onChange, onAmount, children }: { selection: DatasetSelection; amounts: number[]; amount: number; own: string; notes: string[]; columns: { value: string; onOther: () => void }; onChange: Change; onAmount: (value: number) => void; children?: React.ReactNode }) {
  const now = keptNow(selection);
  const { columns, thoughts, limits, main, asks, tokens } = selection;
  const [sure, unclear] = [columns.find((column) => column.sure), columns.find((column) => column.name === asks)];
  const others = columns.filter((column) => column !== sure && column !== unclear && column.name !== main);
  const tick = (column: SelectedColumn) => (value: string, on: boolean) => onChange(ticked(now, column, value, on));
  const good = sure?.values.find((value) => value.name === "yes")?.examples ?? 0;
  const many = selection.answers_cut;
  const said = [...notes, ...(many > 0 ? [`${plural(many, "answer")} kept ${many === 1 ? "is" : "are"} longer than ${count(selection.answer_tokens)} tokens: scores only read the start`] : [])];
  return (
    <div className="picks">
      <dl className="told">
        {unclear && <Judged column={unclear} now={now} onChange={onChange} />}
        {sure && <Told name="Tries"><Choices label="Tries" value={sure.values.every((value) => value.kept) ? "all" : "good"} onChange={(value) => onChange({ ...now, keep: { ...now.keep, [sure.name]: value === "all" ? sure.values.map((entry) => entry.name) : ["yes"] } })} options={[{ value: "good", label: "Only those that passed", count: good }, { value: "all", label: "All of them", note: "Failed answers would be learnt too", count: sure.values.reduce((sum, value) => sum + value.examples, 0) }]} /></Told>}
        {new Set(limits.map((limit) => limit.examples)).size > 1 && <Told name="Longest"><Choices label="Longest row" value={String(tokens)} onChange={(value) => onChange({ ...now, tokens: Number(value) })} options={limits.map((limit) => ({ value: String(limit.tokens), label: `${count(limit.tokens)} tokens`, count: limit.examples }))} /></Told>}
        {said.length > 0 && <Told name="Watch" care>{said.map((note) => <p key={note}>{note}</p>)}</Told>}
        {children}
      </dl>
      <Groups>
        {thoughts && <Group title="Reasoning" value={thoughts.kept ? "Kept" : "Left out"} changed={thoughts.kept}><Choices label="Reasoning" value={thoughts.kept ? "keep" : "leave"} onChange={(value) => onChange({ ...now, thoughts: value === "keep" })} options={[{ value: "leave", label: "Leave it out", count: thoughts.without }, { value: "keep", label: "Keep it", note: `Longer rows, and it counts in the ${count(selection.answer_tokens)} tokens that the scores read`, count: thoughts.with }]} /></Group>}
        {others.map((column) => { const ticks = column.values.filter((value) => value.kept).length; return <Group key={column.name} title={titleOf(column.name)} value={ticks === column.values.length ? `All ${ticks}` : `${ticks} of ${column.values.length}`} changed={ticks < column.values.length}><Ticks column={column} onTick={tick(column)} /></Group>; })}
        <Group title="Take" value={amount < selection.examples ? `${count(amount)} of ${count(selection.examples)}` : `All ${count(amount)}`} changed={amount < selection.examples}>
          {amounts.length > 1 ? <Picker label="Rows to take" value={String(amount)} onChange={(value) => onAmount(Number(value))} options={amounts.map((value) => ({ value: String(value), label: count(value) }))} /> : null}
          <p className="quiet">{amount < selection.examples && `Drawn at random${main ? `, so each ${spaced(main)} keeps its share` : ""}. `}1 in 10 is kept aside, and {own ? `its own ${own} part is the test` : "some are the test"}.</p>
        </Group>
        <Group title="Columns" value={chosen.value} changed={false}><PlainButton onClick={chosen.onOther}>Other columns</PlainButton></Group>
        <TrainingOf training={selection.training} />
      </Groups>
    </div>
  );
}

const isAdvised = (training: DatasetSelection["training"]): training is AdvisedTraining => training !== null && training.none === "";
export const TotalOf = ({ training }: { training: DatasetSelection["training"] }) => (isAdvised(training) ? <><b>{training.usd > 0 ? `About ${usd(training.usd)}` : "Free"}</b><span>about {minutes(training.seconds)}</span></> : null);

type Machines = ReturnType<typeof useStudio>["studio"];
const machineOf = (studio: Machines, place: TrainingPlace) => (place.gpu === "mac" ? "this Mac" : `an ${studio?.gpus.find((machine) => machine.id === place.gpu)?.name.replace("Modal, ", "") ?? place.gpu} at Modal`);

/** What training on these rows would take, from the same estimate as the page where it is approved. */
export function Needs({ training, take, every }: Pick<DatasetSelection, "training" | "take" | "every">) {
  const { studio } = useStudio();
  if (!training) return null;
  const said = (one: AdvisedTraining) => `about ${minutes(one.seconds)} ${every && one.gpu !== "mac" ? "at Modal" : `on ${machineOf(studio, one)}`}, ${one.passes < one.usual ? `${plural(one.passes, "pass", "passes")} instead of ${one.usual}, ` : ""}${one.usd > 0 ? `about ${usd(one.usd)}` : "free"}`;
  if (!isAdvised(training)) return training.none === "few" ? <>Keep at least {training.least} rows to train on them.</> : <span className="care">Too long to train in {training.minutes} minutes. Take fewer rows, or shorter ones.</span>;
  if (!every) return <>Training: {said(training)}.</>;
  return <>Take {count(take)} rows: {said(training)}. All {count(every.rows)}: {isAdvised(every) ? said(every) : `too long to train in ${training.minutes} minutes`}.</>;
}

function TrainingOf({ training }: { training: DatasetSelection["training"] }) {
  const { studio } = useStudio();
  if (!isAdvised(training)) return null;
  const { other, passes, learn, aside, test, rank, rate, batch } = training;
  const facts: [string, React.ReactNode][] = [
    ["Memory", `${memory(training.memory_gb, false)} of ${training.has_gb}`], ["Stops by itself", `After ${plural(training.patience, "check")} without progress`],
    ["Rows", `${count(learn)} to learn from, ${count(aside)} aside, ${count(test)} for the test`], ["Average row", `${count(training.tokens)} tokens`],
    ["Settings", `Rank ${rank}, rate ${settingValue(rate)}, ${batch} rows at a time`],
    ...(other ? [[other.gpu === "mac" ? "On this Mac" : "At Modal", `About ${minutes(other.seconds)}${other.gpu === "mac" ? "" : ` on ${machineOf(studio, other).replace(" at Modal", "")}`} and ${memory(other.memory_gb)}, ${other.usd > 0 ? `about ${usd(other.usd)}` : "free"}${other.late ? ". Over the time that a training can take" : ""}`] as [string, string]] : []),
  ];
  return (
    <Group title="Training" value={`${training.method}, ${plural(passes, "pass", "passes")}${training.usual > passes ? ` instead of ${training.usual}, to fit in ${training.minutes} min` : ""}`} changed={false}>
      <dl className="plain-facts">{facts.map(([name, value]) => <div key={name}><dt>{name}</dt><dd className="num">{value}</dd></div>)}</dl>
      <p className="quiet">Estimated for {training.model}.{!training.tried && " Few trainings with texts this long have been measured."} Nothing starts before you approve it.</p>
    </Group>
  );
}

/** What shows while every row is read and measured: the parts, and the first rows as Hugging Face sent them. */
export const FirstRows = ({ rows }: { rows: DatasetParts["rows"] }) => rows.length === 0 ? null : (
  <section aria-label="The first rows">
    <p className="quiet rows-bar">The first rows</p>
    <table className="table read-table" data-free="true"><colgroup><col /><col /></colgroup><thead><tr><th>It reads</th><th>It answers</th></tr></thead>
      <tbody>{rows.map((row, index) => <tr key={index}><td><span className="two-lines">{brief(row.message)}</span></td><td><span className="two-lines">{brief(row.answer)}</span></td></tr>)}</tbody></table>
  </section>
);
