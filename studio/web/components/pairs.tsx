"use client";

import Link from "next/link";
import { Vista } from "@/components/hills";
import { count } from "@/lib/format";
import type { ChosenDataset } from "@/lib/types";

const LONG = 40;
const MOST_FIELDS = 3;
const BLANK = /(\{\{[^{}\n]{1,60}\}\}|\[(?:NAME|EMAIL|PHONE|ADDRESS|CARD|IBAN|ORDER|FOLDER|SECRET|WORD)\])/;
const PAIR = " <> ";

type Call = { tool: string; arguments: Record<string, unknown> };
const said = (value: unknown): string => (typeof value === "string" ? value : JSON.stringify(value));
const isCall = (held: unknown): held is Call => typeof held === "object" && held !== null && "tool" in held && "arguments" in held;

/** A JSON answer as names and values. Extraction sets write them as objects, as entities with types, or as "value <> name". */
function fieldsOf(held: unknown): [string, string][] | null {
  if (Array.isArray(held)) {
    if (held.every((item) => typeof item === "string" && item.includes(PAIR))) return (held as string[]).map((item) => [item.slice(item.lastIndexOf(PAIR) + PAIR.length), item.slice(0, item.lastIndexOf(PAIR))]);
    if (held.every((item) => typeof item === "object" && item !== null && "entity" in item && "types" in item)) return (held as { entity: unknown; types: unknown }[]).map(({ entity, types }) => [[types].flat().join(", "), said(entity)]);
    return null;
  }
  return typeof held === "object" && held !== null ? Object.entries(held).map(([name, value]) => [name, said(value)]) : null;
}
function parsed(text: string): unknown {
  try {
    return /^[[{]/.test(text) ? JSON.parse(text) : null;
  } catch {
    return null;
  }
}

/** Text with its blanks and its hidden words marked. */
export const WithBlanks = ({ children }: { children: string }) => children.split(BLANK).map((part, index) => (BLANK.test(part) ? <mark key={index} className="blank">{part}</mark> : part));

/** What the model answers: a call as a line of code, details as names and values, anything else as text. */
export function Gives({ answer, code, most = MOST_FIELDS }: { answer: string; code?: boolean; most?: number }) {
  const held = parsed(answer);
  const calls = isCall(held) ? [held] : Array.isArray(held) && held.length > 0 && held.every(isCall) ? held : null;
  if (calls) return calls.map((call, index) => <code key={index} className="call-line">{call.tool}({Object.entries(call.arguments).map(([name, value], place) => <span key={name}>{place > 0 && ", "}<i>{name}: </i>{said(value)}</span>)})</code>);
  const fields = fieldsOf(held);
  if (fields && fields.length > 0) return <span className="fields">{fields.slice(0, most).map(([name, value], index) => <span key={index}><i>{name}</i> {value}</span>)}{fields.length > most && <span><i>and {fields.length - most} more</i></span>}</span>;
  return code ? <code className="call-line">{answer}</code> : <WithBlanks>{answer}</WithBlanks>;
}

export const nameOf = (id: string) => (id.split("/").at(-1) ?? id).replace(/[-_]+/g, " ");
export const publisherOf = (id: string) => (id.includes("/") ? id.split("/")[0]! : "Hugging Face");
/** `from` holds the words of the search to go back to. */
export const hrefOfDataset = (id: string, part = "", from = "") => `/dataset/?${new URLSearchParams({ id, ...(part && { part }), ...(from && { q: from }) })}`;
/** What is already on this Mac: a file or conversations. */
export const hrefOfOwn = (id: string) => `/dataset/?${new URLSearchParams({ file: id })}`;
export const isQuery = (answer: string) => /^(SELECT|INSERT|UPDATE|DELETE|CREATE|WITH)\b/.test(answer);

type Pair = Omit<ChosenDataset, "goal" | "language" | "same"> & { care?: string[] };
/** One dataset: what the model would read, then what it would answer. An empty band when nearly all the answers are of one type. */
export const DatasetPair = ({ entry, copies = [], from }: { entry: Pair; copies?: Pair[]; from?: string }) => (
  <li className="pair">
    {entry.hills.length > 0 ? <Vista values={entry.hills} seed={entry.rows} /> : <span className="vista flat" aria-hidden />}
    <div className="reads-one"><Link href={hrefOfDataset(entry.dataset, entry.config, from)} data-tip={entry.dataset}>{entry.name}, by {entry.by}</Link><p>{entry.message}</p>{copies.length > 0 && <div className="copies">Also published by {copies.map((copy, index) => <span key={copy.dataset}>{index > 0 && ", "}<Link href={hrefOfDataset(copy.dataset, copy.config, from)} data-tip={copy.dataset}>{copy.by}</Link></span>)}</div>}</div>
    <div className="gives" data-long={parsed(entry.answer) === null && entry.answer.length > LONG}><span>{entry.says}</span><p><Gives answer={entry.answer} code={isQuery(entry.answer)} /></p></div>
    <div className="much num">{count(entry.rows)} examples{entry.care?.map((care) => <span key={care} className="care">{care}</span>)}</div>
  </li>
);
