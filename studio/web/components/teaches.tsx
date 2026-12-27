"use client";

import { useState } from "react";
import { Picker, PlainButton } from "@/components/kit";
import { evened, Landscape } from "@/components/landscape";
import { Gives, isQuery, WithBlanks } from "@/components/pairs";
import { count } from "@/lib/format";
import type { DatasetAnswer } from "@/lib/types";

type Answer = Pick<DatasetAnswer, "kind" | "hills" | "hills_are" | "one_kind" | "counted" | "examples">;
const ROWS_SHOWN = 6;
const FIELDS_SHOWN = 2;
const SHORT_KINDS = ["labels", "many_labels", "numbers"];
const LONG_ANSWER = 32;

/** The hills of one answer. Nothing when its answers are nearly all of one type. */
export function AnswerHills({ answer, seed, even = false, note = "", picked, onPick }: { answer: Answer; seed: number; even?: boolean; note?: string; picked?: string; onPick?: (name: string) => void }) {
  if (answer.one_kind) return null;
  const { rows, whole } = answer.counted;
  return <Landscape types={even ? evened(answer.hills) : answer.hills} each={answer.hills_are} note={note || (whole ? "" : `Counted on ${count(rows)} rows.`)} seed={seed} picked={picked} onPick={onPick} />;
}

/** What the model reads beside the message, in the words of the table. */
const BESIDE: Record<string, string> = { tools: "its tools", schema: "its tables", sql_context: "its tables", choices: "its choices", options: "its choices", passage: "its text", context: "its text", input: "its text" };
export const readsWith = (names: string[]) => (names.length === 0 ? "It reads" : `It reads, with ${[...new Set(names.map((name) => BESIDE[name.toLowerCase()] ?? name.replaceAll("_", " ")))].join(" and ")}`);

export function Rows({ answer, reads, picked, onEvery }: { answer: Answer; reads: string; picked: string; onEvery: () => void }) {
  const [from, setFrom] = useState(0);
  const every = answer.examples.filter((row) => (picked ? row.type === picked : row.mixed));
  const shown = every.length <= ROWS_SHOWN ? every : Array.from({ length: ROWS_SHOWN }, (_, index) => every[(from + index) % every.length]!);
  const free = !SHORT_KINDS.includes(answer.kind) || shown.some((row) => row.answer.length > LONG_ANSWER);
  return (
    <section aria-label="Examples">
      {shown.length === 0 ? <p className="quiet none-here">There is none that can be shown here.</p> : (
        <table className="table read-table" data-free={free}>
          <colgroup><col /><col /></colgroup>
          <thead><tr><th>{reads}</th><th>It answers</th></tr></thead>
          <tbody>
            {shown.map((row, index) => <tr key={index}><td data-tip={row.message}>{free ? <span className="two-lines"><WithBlanks>{row.message}</WithBlanks></span> : <WithBlanks>{row.message}</WithBlanks>}</td><td>{free ? <span className="two-lines"><Gives answer={row.answer} most={FIELDS_SHOWN} code={isQuery(row.answer)} /></span> : <WithBlanks>{row.answer}</WithBlanks>}</td></tr>)}
          </tbody>
        </table>
      )}
      <p className="after">{picked ? <PlainButton onClick={onEvery}>Show every {answer.hills_are || "type"}</PlainButton> : every.length > ROWS_SHOWN && <PlainButton onClick={() => setFrom((before) => before + ROWS_SHOWN)}>Other examples</PlainButton>}</p>
    </section>
  );
}

export const Told = ({ name, care, num, children }: { name: string; care?: boolean; num?: boolean; children: React.ReactNode }) => <div data-care={care || undefined}><dt>{name}</dt><dd className={num ? "num" : undefined}>{children}</dd></div>;

/** Evening the labels, offered only when one of them would be right most of the time. */
export const Evening = ({ even, onEven }: { even: boolean; onEven: (even: boolean) => void }) => (
  <Told name="Labels"><Picker label="How many of each label" value={even ? "even" : ""} onChange={(value) => onEven(value === "even")} options={[{ value: "", label: "As they are" }, { value: "even", label: "Even them out" }]} /><span>{even ? "Only in what it learns. The test keeps the real balance." : "The test keeps the real balance either way."}</span></Told>
);
export const EVENED = "Even: it learns from as many of the most common label as of the second one.";
