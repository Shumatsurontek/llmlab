"use client";

import { Fragment, useEffect, useState } from "react";
import { Closed } from "@/components/bringing";
import { AnswerHills } from "@/components/teaches";
import type { ColumnsChosen, DatasetSummary } from "@/lib/types";

const TEXTS = ["text"];
const ANSWERS = ["text", "label", "number"];
const READS = [...TEXTS, "choices", "number", "label", "tools"];

/** What the columns become when one more, or one less, is read. The first text is the message, and the others go with it. */
function reading(columns: DatasetSummary["columns"], chosen: ColumnsChosen, names: string[], answer: string): ColumnsChosen {
  const kindOf = (name: string) => columns.find((column) => column.name === name)?.kind ?? "";
  const read = columns.map((column) => column.name).filter((name) => names.includes(name) && name !== answer);
  const talk = read.find((name) => kindOf(name) === "messages") ?? "";
  if (talk) return { ...chosen, messages: talk, question: "", answer: "", choices: "", more: read.filter((name) => name !== talk && READS.includes(kindOf(name))) };
  const question = read.includes(chosen.question) ? chosen.question : read.find((name) => TEXTS.includes(kindOf(name))) ?? "";
  const choices = read.find((name) => kindOf(name) === "choices") ?? "";
  return { ...chosen, messages: "", system: "", question, answer, choices, more: read.filter((name) => name !== question && name !== choices) };
}
const namesOf = (chosen: ColumnsChosen) => [chosen.messages, chosen.question, ...chosen.more, chosen.choices].filter(Boolean);

/** Which columns the model reads, and the one it answers with. The title and the hills change at each click. */
export function Columns({ from, summary, busy, onChange }: { from: React.ReactNode; summary: DatasetSummary; busy: boolean; onChange: (chosen: ColumnsChosen) => void }) {
  const { columns, stop } = summary;
  const [chosen, setChosen] = useState(summary.chosen);
  useEffect(() => setChosen(summary.chosen), [summary.chosen]);
  const change = (next: ColumnsChosen) => { setChosen(next); onChange(next); };
  const answer = summary.answers[0];
  const reads = namesOf(chosen);
  const title = stop || !answer ? "What should it learn?" : answer.title;
  const line = busy ? "Reading its rows." : reads.length === 0 ? "Choose at least one column to read." : stop || answer?.why;
  return (
    <>
      <Closed from={from} title={title} line={line} />
      {answer && !stop && <AnswerHills answer={answer} seed={summary.rows} />}
      <table className="table columns-table">
        <thead><tr><th>Column</th><th>In the first rows</th><th>It reads</th><th>It answers</th></tr></thead>
        <tbody>
          {columns.map(({ name, kind, firsts }) => {
            const [read, given] = [reads.includes(name), chosen.answer === name];
            return (
              <tr key={name} data-used={read || given}>
                <td data-tip={name}><span className="two-lines">{name.split(/(?<=[_.-])/).map((part, index) => <Fragment key={index}>{index > 0 && <wbr />}{part}</Fragment>)}</span></td>
                <td>{firsts.map((text, index) => <span key={index} className="one-line">{text || "Empty"}</span>)}</td>
                <td><label><input type="checkbox" className="check" checked={read} disabled={given || ![...READS, "messages"].includes(kind)} aria-label={`It reads ${name}`} onChange={() => change(reading(columns, chosen, read ? reads.filter((one) => one !== name) : [...reads, name], chosen.answer))} /></label></td>
                <td><label><input type="radio" className="radio" name="gives" checked={given} disabled={!ANSWERS.includes(kind)} aria-label={`It answers with ${name}`} onChange={() => change(reading(columns, chosen, reads.filter((one) => one !== chosen.messages), name))} /></label></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </>
  );
}
