"use client";

import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { Button, Confirm, Loading, Notice, PlainField, TextButton } from "@/components/kit";
import { Glyph } from "@/components/glyph";
import { Squirrel } from "@/components/squirrel";
import { messageOf, post } from "@/lib/api";
import { count } from "@/lib/format";
import type { NamePlace, TraceChoices, TraceReport, TraceTalk } from "@/lib/types";
import { useReading } from "@/lib/reading";
import { useLoaded } from "@/lib/use-loaded";

type Children = { children?: React.ReactNode };
type Message = TraceTalk["messages"][number];

const FILES = ".jsonl,.json,.ndjson,.parquet,.csv";
const MOST_SHOWN = 1_200;
const NAMES: Record<string, string> = { email: "an email", card: "a card number", iban: "a bank account", phone: "a phone number", address: "an address", order: "an order number", folder: "a folder name", name: "a name", secret: "a password or a key", word: "a word you added" };
const WHO: Record<string, string> = { system: "Instructions", user: "Person", assistant: "Model", tool: "Result of a tool" };

export const Side = ({ children }: Children) => <div className="trace">{children}</div>;
export const Duo = ({ children }: Children) => <div className="duo section">{children}</div>;

/** Reads files for this page, and says what happens in a line at its top. */
export function useFiles(into: string | undefined, done: (report: TraceReport) => void) {
  const { add, now, failure } = useReading(into, done);
  const message = now ? <Notice tone="quiet">Reading {now} on this Mac…</Notice> : failure?.error && (
    <Notice tone="error" action={failure.whole > 0 && <Button onClick={failure.retry}>Use the {count(failure.whole)} whole lines</Button>}>{failure.error}</Notice>
  );
  return { add, reading: now !== "", message };
}

const LISTENING: string[] = [];
type Adding = Children & { off?: boolean; look?: "main" | "plain"; busy: boolean; within?: ".panel"; onFiles: (files: File[]) => void };
/** The button opens the choice of files. Unless `off`, files can also be dropped on the page, or on the panel when it is beside another page. */
export function AddFiles({ off, look, busy, within, onFiles, children }: Adding) {
  const [over, setOver] = useState(false);
  useEffect(() => {
    if (off) return;
    const zone = within ?? "main";
    LISTENING.push(zone);
    const mine = (event: DragEvent) => {
      if (!event.dataTransfer?.types.includes("Files")) return false;
      const panel = event.target instanceof Element && event.target.closest(".panel") !== null;
      return panel && LISTENING.includes(".panel") ? within === ".panel" : !within;
    };
    const drag = (event: DragEvent) => { if (mine(event)) event.preventDefault(); setOver(mine(event)); };
    const leave = (event: DragEvent) => { if (!event.relatedTarget) setOver(false); };
    const drop = (event: DragEvent) => {
      setOver(false);
      if (!mine(event)) return;
      event.preventDefault();
      if (!busy) onFiles([...event.dataTransfer!.files]);
    };
    window.addEventListener("dragover", drag);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => { LISTENING.splice(LISTENING.indexOf(zone), 1); window.removeEventListener("dragover", drag); window.removeEventListener("dragleave", leave); window.removeEventListener("drop", drop); };
  }, [off, busy, within, onFiles]);
  const zone = over && document.querySelector(within ?? "main");
  return (
    <>
      <label className={look === "plain" ? "plain" : "button"} data-kind={look === "main" ? "main" : undefined} data-files data-off={busy || undefined}>
        {children}
        <input type="file" multiple accept={FILES} disabled={busy} onChange={(event) => { const files = [...(event.target.files ?? [])]; event.target.value = ""; if (files.length > 0) onFiles(files); }} />
      </label>
      {zone && createPortal(<div className="drop" aria-hidden><Squirrel size={72} /><h2>Drop to read it on this Mac</h2><p>JSON, JSONL, CSV or Parquet, up to 100 MB. Nothing is sent.</p></div>, zone)}
    </>
  );
}

export function DeleteImport({ onDelete }: { onDelete: () => void }) {
  return (
    <Confirm title="Delete this import?" action="Delete" keep="Keep it" danger onConfirm={onDelete} trigger={<button type="button">Delete</button>}>
      What the studio read is deleted from this Mac. Your own files and any use case made from them stay.
    </Confirm>
  );
}

const textOf = (message: Message) => message.pieces.map((piece) => piece.text).join("");
const isOneCall = (found: unknown) => typeof found === "object" && found !== null && "tool" in found && "arguments" in found && Object.keys(found).length === 2;
/** One or more tool calls as the studio writes them, whichever format they came from. */
export function isCall(message: Message): boolean {
  try {
    const found: unknown = JSON.parse(textOf(message));
    return Array.isArray(found) ? found.length > 0 && found.every(isOneCall) : isOneCall(found);
  } catch {
    return false;
  }
}

export const Hidden = ({ piece }: { piece: { text: string; kind?: string } }) => <span className="mask" data-tip={`Replaced: ${NAMES[piece.kind!] ?? piece.kind}`} data-tip-always>{piece.text}</span>;

/** `onName` makes each masked name a button, which gets its place in the message. */
function Words({ pieces, onName }: { pieces: Message["pieces"]; onName?: (piece: number) => void }) {
  const [whole, setWhole] = useState(false);
  const length = pieces.reduce((sum, piece) => sum + piece.text.length, 0);
  let room = whole ? Infinity : MOST_SHOWN;
  const shown = pieces.flatMap((piece, place) => {
    const text = piece.text.slice(0, Math.max(0, room));
    room -= piece.text.length;
    return text ? [{ ...piece, text, place }] : [];
  });
  return (
    <p>
      {shown.map((piece) => !piece.kind ? piece.text : onName && piece.kind === "name" ? <button key={piece.place} type="button" className="mask mask-button" data-tip="Replaced: a name. Press to see the real one." data-tip-always onClick={() => onName(piece.place)}>{piece.text}</button> : <Hidden key={piece.place} piece={piece} />)}
      {!whole && length > MOST_SHOWN && <>… <TextButton onClick={() => setWhole(true)}>Show {count(length - MOST_SHOWN)} more characters</TextButton></>}
    </p>
  );
}

export type Learning = Pick<TraceChoices, "answers"> & { kind: "calls" | "text" | null };
/** One masked conversation. With `learning`, the answers that the model will copy are outlined. */
export function Conversation({ path, version, learning, onName }: { path: string; version?: number; learning?: Learning; onName?: (message: number, piece: number) => void }) {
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
        const note = learning && message.role === "assistant" ? state(message) || "Follows no message or result, not learned" : "";
        return (
          <div key={index} className="turn" data-by={message.role === "assistant" ? "shop" : "customer"} data-learn={note === "Learned" || undefined}>
            <span className={message.role === "user" || message.role === "assistant" ? "sr-only" : "small"}>{WHO[message.role] ?? message.role}</span>
            <Words pieces={message.pieces} onName={onName && ((piece) => onName(index, piece))} />
            {note && <span className="small">{note}</span>}
          </div>
        );
      })}
    </>
  );
}

/** Goes through a few conversations, one at a time. */
export function Reader({ of, one = "Conversation", path, ids, version, learning, tools, start = 0, onName, children }: Children & { of: string; one?: string; path: string; ids: string[]; version?: number; learning?: Learning; tools?: React.ReactNode; start?: number; onName?: (place: NamePlace, at: number) => void }) {
  const [at, setAt] = useState(start);
  const place = Math.min(at, ids.length - 1);
  if (ids.length === 0) return <div className="turns"><p className="quiet">None to read.</p></div>;
  return (
    <section className="turns" aria-label={of}>
      <div className="turns-head">
        <span className="quiet num" aria-live="polite">{one} {place + 1} of {ids.length}</span>
        <span className="turns-tools">{tools}<Button disabled={ids.length < 2} onClick={() => setAt((place + 1) % ids.length)}>Next</Button></span>
      </div>
      <Conversation path={`${path}/conversation?id=${encodeURIComponent(ids[place]!)}`} version={version} learning={learning} onName={onName && ((message, piece) => onName({ conversation: ids[place]!, message, piece }, place))} />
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
      <p className="small quiet" role="status">{said || "Blue words were replaced. Press a name to see what it hides. If you see a real name in plain text, select it, then press Mask a word."}</p>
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

export type MadePart = { title: string; text: React.ReactNode; note?: React.ReactNode; action?: React.ReactNode; left?: boolean };
export function Made({ items }: { items: MadePart[] }) {
  return (
    <div className="parts">
      {items.map((item) => <section key={item.title} className="part">{item.left ? <span className="todo" role="img" aria-label="To do" /> : <Glyph name="check" />}<h2>{item.title}</h2><div><p>{item.text}</p>{item.note && <p>{item.note}</p>}</div>{item.action}</section>)}
    </div>
  );
}
