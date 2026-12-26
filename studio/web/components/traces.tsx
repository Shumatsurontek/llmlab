"use client";

import { useEffect, useState } from "react";
import { Button, Confirm, Loading, Notice, PlainField, TextButton } from "@/components/kit";
import { Glyph } from "@/components/glyph";
import { ApiError, messageOf, post } from "@/lib/api";
import { count } from "@/lib/format";
import type { TraceChoices, TraceReport, TraceTalk } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

type Children = { children?: React.ReactNode };
type Message = TraceTalk["messages"][number];

const FILES = ".jsonl,.json,.ndjson,.parquet";
const MOST_SHOWN = 1_200;
const NAMES: Record<string, string> = { email: "an email", card: "a card number", iban: "a bank account", phone: "a phone number", address: "an address", order: "an order number", folder: "a folder name", name: "a name", secret: "a password or a key", word: "a word you added" };
const WHO: Record<string, string> = { system: "Instructions", user: "Person", assistant: "Model", tool: "Result of a tool" };

export const Side = ({ children }: Children) => <div className="trace">{children}</div>;
export const Duo = ({ children }: Children) => <div className="duo section">{children}</div>;

/** Adds files one after the other. A file that stops in the middle asks before it uses its whole lines. */
export function useFiles(into: string | undefined, done: (report: TraceReport) => void) {
  const [reading, setReading] = useState("");
  const [error, setError] = useState("");
  const [cut, setCut] = useState<{ file: File; rest: File[]; whole: number; into: string | undefined } | null>(null);
  const add = async (files: File[], target = into, wholeOnly = false) => {
    setError("");
    setCut(null);
    let known = target;
    let report: TraceReport | null = null;
    for (const [index, file] of files.entries()) {
      setReading(file.name);
      const query = new URLSearchParams({ name: file.name, whole_lines_only: String(wholeOnly && index === 0), ...(known && { into: known }) });
      try {
        report = await post<TraceReport>(`/traces/files?${query}`, file);
        known = report.id;
      } catch (problem) {
        setError(messageOf(problem));
        if (problem instanceof ApiError && problem.whole) setCut({ file, rest: files.slice(index + 1), whole: problem.whole, into: known });
        break;
      }
    }
    setReading("");
    if (report) done(report);
  };
  const message = reading ? <Notice tone="quiet">Reading {reading} on this Mac…</Notice> : error && (
    <Notice tone="error" action={cut && <Button onClick={() => void add([cut.file, ...cut.rest], cut.into, true)}>Use the {count(cut.whole)} whole lines</Button>}>{error}</Notice>
  );
  return { add: (files: File[]) => void add(files), reading: reading !== "", message };
}

/** The button opens the choice of files. Files can also be dropped anywhere on the page. */
export function AddFiles({ main, busy, onFiles, children }: Children & { main?: boolean; busy: boolean; onFiles: (files: File[]) => void }) {
  const [over, setOver] = useState(false);
  useEffect(() => {
    const holds = (event: DragEvent) => event.dataTransfer?.types.includes("Files") ?? false;
    const drag = (event: DragEvent) => { if (holds(event)) { event.preventDefault(); setOver(true); } };
    const leave = (event: DragEvent) => { if (!event.relatedTarget) setOver(false); };
    const drop = (event: DragEvent) => {
      if (!holds(event)) return;
      event.preventDefault();
      setOver(false);
      if (!busy) onFiles([...event.dataTransfer!.files]);
    };
    window.addEventListener("dragover", drag);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => { window.removeEventListener("dragover", drag); window.removeEventListener("dragleave", leave); window.removeEventListener("drop", drop); };
  }, [busy, onFiles]);
  return (
    <>
      <label className="button" data-kind={main ? "main" : undefined} data-files data-off={busy || undefined}>
        {children}
        <input type="file" multiple accept={FILES} disabled={busy} onChange={(event) => { const files = [...(event.target.files ?? [])]; event.target.value = ""; if (files.length > 0) onFiles(files); }} />
      </label>
      {over && <div className="drop-here" aria-hidden>Drop the files here</div>}
    </>
  );
}

export function DeleteImport({ onDelete }: { onDelete: () => void }) {
  return (
    <Confirm title="Delete this import?" action="Delete" keep="Keep it" danger onConfirm={onDelete} trigger={<button type="button">Delete</button>}>
      The conversations read from these files are deleted from this Mac. Your own files and any use case made from them stay.
    </Confirm>
  );
}

const textOf = (message: Message) => message.pieces.map((piece) => piece.text).join("");
/** A tool call as the studio writes it, whichever format it came from. */
export function isCall(message: Message): boolean {
  try {
    const found: unknown = JSON.parse(textOf(message));
    return typeof found === "object" && found !== null && "tool" in found && "arguments" in found && Object.keys(found).length === 2;
  } catch {
    return false;
  }
}

function Words({ pieces }: { pieces: Message["pieces"] }) {
  const [whole, setWhole] = useState(false);
  const length = pieces.reduce((sum, piece) => sum + piece.text.length, 0);
  let room = whole ? Infinity : MOST_SHOWN;
  const shown = pieces.flatMap((piece) => {
    const text = piece.text.slice(0, Math.max(0, room));
    room -= piece.text.length;
    return text ? [{ ...piece, text }] : [];
  });
  return (
    <p>
      {shown.map((piece, index) => piece.kind ? <span key={index} className="mask" data-tip={`Replaced: ${NAMES[piece.kind] ?? piece.kind}`} data-tip-always>{piece.text}</span> : piece.text)}
      {!whole && length > MOST_SHOWN && <>… <TextButton onClick={() => setWhole(true)}>Show {count(length - MOST_SHOWN)} more characters</TextButton></>}
    </p>
  );
}

export type Learning = Pick<TraceChoices, "answers"> & { kind: "calls" | "text" | null };
/** One masked conversation. With `learning`, the answers that the model will copy are outlined. */
export function Conversation({ path, version, learning }: { path: string; version?: number; learning?: Learning }) {
  const { data, error, reload } = useLoaded<TraceTalk>(path);
  useEffect(() => { if (version) void reload(); }, [version, reload]);
  if (error) return <Notice tone="error">{error}</Notice>;
  if (!data) return <Loading />;
  const wanted = data.messages.filter((message) => message.answer && (!learning?.kind || isCall(message) === (learning.kind === "calls")));
  const last = wanted.at(-1);
  const state = (message: Message) => !message.answer ? "" : !message.fits ? "Too long to learn" : !wanted.includes(message) ? "Another kind of answer" : learning?.answers === "last" && message !== last ? "Not learned" : "Learned";
  return (
    <>
      {data.problem && <Notice tone="quiet">{data.problem}.</Notice>}
      {data.messages.map((message, index) => {
        const note = learning && message.role === "assistant" ? state(message) || "After a tool result, not learned yet" : "";
        return (
          <div key={index} className="turn" data-by={message.role === "assistant" ? "shop" : "customer"} data-learn={note === "Learned" || undefined}>
            <span className={message.role === "user" || message.role === "assistant" ? "sr-only" : "small"}>{WHO[message.role] ?? message.role}</span>
            <Words pieces={message.pieces} />
            {note && <span className="small">{note}</span>}
          </div>
        );
      })}
    </>
  );
}

/** Goes through a few conversations, one at a time. */
export function Reader({ of, path, ids, version, learning, tools, children }: Children & { of: string; path: string; ids: string[]; version?: number; learning?: Learning; tools?: React.ReactNode }) {
  const [at, setAt] = useState(0);
  const place = Math.min(at, ids.length - 1);
  if (ids.length === 0) return <div className="turns"><p className="quiet">None to read.</p></div>;
  return (
    <section className="turns" aria-label={of}>
      <div className="turns-head">
        <span className="quiet num" aria-live="polite">Conversation {place + 1} of {ids.length}</span>
        <span className="turns-tools">{tools}<Button disabled={ids.length < 2} onClick={() => setAt((place + 1) % ids.length)}>Next</Button></span>
      </div>
      <Conversation path={`${path}/conversation?id=${encodeURIComponent(ids[place]!)}`} version={version} learning={learning} />
      {children}
    </section>
  );
}

const inTurns = (node: Node | null) => (node instanceof Element ? node : node?.parentElement)?.closest(".turn > p");
/** Masks the selected word at once. Without a selection, it asks for the word: a keyboard can then do the same. */
export function useMask(id: string, done: () => void) {
  const [asking, setAsking] = useState(false);
  const [word, setWord] = useState("");
  const [said, setSaid] = useState("");
  const [failed, setFailed] = useState("");
  const [picked, setPicked] = useState("");
  useEffect(() => {
    const look = () => {
      const chosen = document.getSelection();
      if (chosen && !chosen.isCollapsed) setPicked(inTurns(chosen.anchorNode) ? chosen.toString().trim() : "");
    };
    document.addEventListener("selectionchange", look);
    return () => document.removeEventListener("selectionchange", look);
  }, []);
  const mask = async (chosen: string) => {
    setFailed("");
    try {
      const { masked_in: places = 0 } = await post<TraceReport>(`/traces/${id}/words`, { word: chosen });
      setSaid(`Masked in ${count(places)} ${places === 1 ? "conversation" : "conversations"}.`);
      setAsking(false);
      setWord("");
      setPicked("");
      done();
    } catch (problem) {
      setFailed(messageOf(problem));
    }
  };
  const button = <Button onClick={() => (picked ? void mask(picked) : setAsking(true))}>Mask a word</Button>;
  const form = (
    <>
      {asking && (
        <form className="inline-form" onSubmit={(event) => { event.preventDefault(); void mask(word); }}>
          <PlainField aria-label="Word or name to mask" placeholder="A name you can still read" autoFocus value={word} onChange={(event) => setWord(event.target.value)} />
          <Button type="submit" disabled={!word.trim()}>Mask it everywhere</Button>
        </form>
      )}
      {failed && <p className="refusal" role="alert">{failed}</p>}
      <p className="small quiet" role="status">{said || "Blue words were replaced. If you see a real name in plain text, select it, then press Mask a word. It is masked everywhere."}</p>
    </>
  );
  return { button, form };
}

type Part = { name: string; count: number; kind: "learn" | "aside" | "out" | "test"; color: string };
export function Share({ parts }: { parts: Part[] }) {
  return (
    <>
      <div className="share" role="img" aria-label={`How the conversations are shared: ${parts.map((part) => `${part.name} ${part.count}`).join(", ")}`}>
        {parts.filter((part) => part.count > 0).map((part) => <i key={part.kind} data-kind={part.kind} style={{ "--n": part.count } as React.CSSProperties} />)}
      </div>
      <dl className="keys num">{parts.map((part) => <div key={part.kind} style={{ "--c": `var(${part.color})` } as React.CSSProperties}><dt>{part.name}</dt><dd>{count(part.count)}</dd></div>)}</dl>
    </>
  );
}

export function Made({ items }: { items: { title: string; text: string; note?: React.ReactNode; action?: React.ReactNode }[] }) {
  return (
    <div className="parts">
      {items.map((item) => <section key={item.title} className="part"><Glyph name="check" /><h2>{item.title}</h2><div><p>{item.text}</p>{item.note && <p>{item.note}</p>}</div>{item.action}</section>)}
    </div>
  );
}
