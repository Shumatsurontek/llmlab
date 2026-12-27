"use client";

import { useState } from "react";
import { Button, Cell, NoRow, OutLink, Picker, Row, Table } from "@/components/kit";
import { count, size } from "@/lib/format";
import { warningOf } from "@/lib/path";
import type { ColumnRole, ColumnsChosen, DatasetLook, FoundDataset, Licence } from "@/lib/types";

type Children = { children?: React.ReactNode };
const SHOWN = 6;
const WIDE_ANSWER_CHARS = 28;
const publisherOf = (id: string) => (id.includes("/") ? id.split("/")[0]! : "Hugging Face");
const nameOf = (id: string) => (id.split("/").at(-1) ?? id).replace(/[-_]+/g, " ");

export const Hub = ({ children }: Children) => <div className="hub">{children}</div>;
export const Chosen = ({ children }: Children) => <section className="chosen" aria-label="The dataset you chose">{children}</section>;

export function SearchBox({ value, focus, onSearch }: { value: string; focus?: boolean; onSearch: (text: string) => void }) {
  const [typed, setTyped] = useState(value);
  return (
    <form className="search" role="search" onSubmit={(event) => { event.preventDefault(); if (typed.trim()) onSearch(typed.trim()); }}>
      <input className="field" type="search" aria-label="Search Hugging Face, or paste a dataset's address" placeholder="Search, or paste an address" autoFocus={focus} value={typed} maxLength={200} onChange={(event) => setTyped(event.target.value)} />
      <Button type="submit">Search</Button>
    </form>
  );
}

/** Before any search. The ideas run at once: a search is free. */
export const Begin = ({ words, ideas, onSearch }: { words: string; ideas: [string, string][]; onSearch: (text: string) => void }) => (
  <div className="talk">
    <div className="hello">
      <h2>Find a dataset on Hugging Face</h2>
      <SearchBox value={words} focus onSearch={onSearch} />
      <div className="ideas">{ideas.map(([label, text]) => <button key={label} type="button" className="idea" onClick={() => onSearch(text)}>{label}</button>)}</div>
      <p className="note">Your search goes to Hugging Face. Nothing else leaves this Mac, and no program that comes with a dataset ever runs.</p>
    </div>
  </div>
);

export function Hits({ found, chosen, note, onPick }: { found: FoundDataset[]; chosen: string; note: string; onPick: (id: string) => void }) {
  const move = (event: React.KeyboardEvent<HTMLElement>) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    const all = [...event.currentTarget.querySelectorAll<HTMLElement>(".hit")];
    const next = step && all[all.indexOf(event.target as HTMLElement) + step];
    if (!next) return;
    event.preventDefault();
    next.focus();
    next.click();
  };
  return (
    <nav className="hits" aria-label="Datasets found" onKeyDown={move}>
      {found.map((entry) => (
        <button key={entry.id} type="button" className="hit" aria-pressed={entry.id === chosen} onClick={() => onPick(entry.id)}>
          <span className="hit-name">{nameOf(entry.id)}</span>
          <span className="hit-note"><span>By {publisherOf(entry.id)}</span>{warningOf(entry) && <span className="care">{warningOf(entry)}</span>}</span>
          <span className="hit-note"><span>{entry.size}{entry.languages && `, ${entry.languages}`}</span></span>
        </button>
      ))}
      <p className="note small">{note}</p>
    </nav>
  );
}
export const HitsWait = () => <div className="hits" aria-hidden>{Array.from({ length: 8 }, (_, index) => <div key={index} className="hit" data-wait="true"><i /><i /></div>)}</div>;

export const Verdict = ({ title, id, link }: { title: string; id: string; link: string }) => <><h2 className="verdict">{title}</h2><p className="under"><OutLink href={link}>{id}</OutLink></p></>;
export const Waits = ({ children }: Children) => <p className="quiet" role="status">{children}</p>;

/** The licence keeps its own name and a link to its text, beside our one sentence about it. A copy can carry another licence than its original. */
export const LicenceLine = ({ licence }: { licence: Licence }) => (
  <>{licence.line} {licence.name && <OutLink href={licence.link}>{licence.name}</OutLink>}{licence.original && <>{licence.name && ", as written on this copy"}. Its original is under <OutLink href={licence.original_link}>{licence.original}</OutLink>.</>}</>
);
export const Lines = ({ items }: { items: { name: string; care?: boolean; text: React.ReactNode }[] }) => (
  <dl className="rows">{items.map((item) => <div key={item.name}><dt className={item.care ? "care" : undefined}>{item.name}</dt><dd>{item.text}</dd></div>)}</dl>
);
export const End = ({ children, note }: Children & { note: string }) => <div className="buttons end">{children}<span className="quiet">{note}</span></div>;

const ONLY_A_NUMBER = /(^|_)id$/i;
const LABELS: Record<ColumnRole, string> = { messages: "Conversation", question: "Reads", answer: "Answers", choices: "Choices", system: "Instructions" };
const KINDS: Record<ColumnRole, string[]> = { messages: ["messages"], question: ["text"], answer: ["text", "label", "number"], choices: ["choices"], system: ["text"] };
export type Picks = { label: string; value: string; options: string[]; labels?: string[]; onChange: (value: string) => void };
const Column = ({ label, value, options, labels, onChange }: Picks) => (
  <span className="column"><span aria-hidden>{label}</span><Picker label={label} value={value} onChange={onChange} options={options.map((name, index) => ({ value: name, label: labels?.[index] ?? (name || "Choose") }))} /></span>
);

/** Which rows and columns are read. A choice only shows when the dataset has more than one. */
export function ColumnPicks({ look, places, onChange, children }: Children & { look: DatasetLook | null; places: Picks[]; onChange: (chosen: ColumnsChosen) => void }) {
  const roles: ColumnRole[] = !look ? [] : look.chosen.messages ? ["messages"] : ["question", "answer", ...(look.columns.some((column) => column.kind === "choices") ? (["choices"] as const) : [])];
  const named = (role: ColumnRole) => look!.columns.filter((column) => KINDS[role].includes(column.kind)).map((column) => column.name);
  const texts = look ? named("question").filter((name) => name !== look.chosen.question && name !== look.chosen.answer && !ONLY_A_NUMBER.test(name)) : [];
  const change = (role: ColumnRole) => (value: string) => onChange({ ...look!.chosen, [role]: value, more: look!.chosen.more.filter((name) => name !== value) });
  return (
    <div className="columns">
      {roles.map((role) => {
        const value = look!.chosen[role];
        const optional = role === "choices";
        return <Column key={role} label={LABELS[role]} value={value} options={optional ? [...named(role), ""] : value ? named(role) : ["", ...named(role)]} labels={optional ? [...named(role), "None"] : undefined} onChange={change(role)} />;
      })}
      {look && !look.chosen.messages && texts.length > 0 && <Column label="Also reads" value={look.chosen.more[0] ?? ""} options={["", ...texts]} labels={["Nothing else", ...texts]} onChange={(value) => onChange({ ...look.chosen, more: value ? [value] : [] })} />}
      {places.map((place) => <Column key={place.label} {...place} />)}
      {children}
    </div>
  );
}

export function RowsSeen({ look, from }: { look: DatasetLook; from: number }) {
  const shown = Array.from({ length: Math.min(SHOWN, look.rows.length) }, (_, index) => look.rows[(from + index) % look.rows.length]!);
  const wide = shown.some((row) => (row.end || row.answer).length > WIDE_ANSWER_CHARS);
  return (
    <Table label="Some of its rows" least={0} columns={[{ label: "Message" }, { label: "Answer", width: wide ? "50%" : 200 }]}>
      {shown.map((row, index) => <Row key={index}><Cell tip={row.message}>{row.message}</Cell><Cell tip={row.answer}>{row.end ? `… ${row.end}` : row.answer}</Cell></Row>)}
      {shown.length === 0 && <NoRow span={2}>The first rows appear here once the columns are chosen.</NoRow>}
    </Table>
  );
}
export const nextRows = (from: number) => from + SHOWN;

/** What an import would take, in the order that a person asks. */
export function takesOf(look: DatasetLook, available: number): string {
  const drawn = look.takes < available ? `${count(look.takes)} rows, drawn at random from ${count(available)}.` : `All ${count(available)} rows.`;
  const test = look.test_from ? `Its own ${look.test_from} part becomes the test, and near copies of it are left out.` : "Some become the test, and near copies of them are left out.";
  return `${drawn} ${test}${look.problems > 0 ? ` ${count(look.problems)} can't be read.` : ""}`;
}
export const costOf = (look: DatasetLook) => `${size(look.bytes)} read, free. The data stays on this Mac.`;
