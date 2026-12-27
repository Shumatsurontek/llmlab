"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Button, Cell, PlainButton, Row, Table } from "@/components/kit";
import { Hidden } from "@/components/traces";
import { messageOf, post, remove } from "@/lib/api";
import { count, plural } from "@/lib/format";
import { latest } from "@/lib/latest";
import type { NamePlace, Revealed, TraceReport } from "@/lib/types";

const same = (one: string, other: string) => one.toLowerCase() === other.toLowerCase();

/** Why it would stay masked in some conversations. The longer name is not shown: only one is asked for. */
function staying({ said, longer }: Revealed): string {
  if (said > 0 && longer > 0) return "it is said as someone’s name, or is part of a longer one";
  return said > 0 ? "it is said as someone’s name" : "it is part of a longer name";
}

/** One masked name at a time, and what the person says of it. The real name lives in this state only. */
export function useNames(report: TraceReport, again: () => Promise<void>) {
  const [seen, setSeen] = useState<Revealed | null>(null);
  const [going, setGoing] = useState<{ names: string[]; at: number } | null>(null);
  const [kept, setKept] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const panel = useRef<HTMLElement>(null);
  const title = useRef<HTMLHeadingElement>(null);
  const path = `/traces/${report.id}`;
  const back = report.names_that_come_back;
  const open = seen !== null && report.shown.some((word) => same(word, seen.name));
  const [asked] = useState(latest);
  const first = useRef<HTMLButtonElement>(null);
  const choice = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => { asked.forget(); setSeen(null); setGoing(null); setBusy(false); setError(""); }, [asked]);
  useEffect(() => {
    window.addEventListener("pagehide", close);
    return () => { window.removeEventListener("pagehide", close); close(); };
  }, [close]);
  useEffect(() => { if (!busy && document.activeElement === document.body) choice.current?.focus({ preventScroll: true }); }, [busy]);
  const leave = () => { close(); requestAnimationFrame(() => first.current?.focus({ preventScroll: true })); };
  const doing = async (work: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try {
      await work();
    } catch (problem) {
      setError(messageOf(problem));
    } finally {
      setBusy(false);
    }
  };
  const reveal = async (place: NamePlace, inList: typeof going) => {
    const { conversation, message, piece } = place;
    await asked.only(() => post<Revealed>(`${path}/reveal`, { conversation, message, piece }), (found) => {
      setSeen(found);
      setGoing(inList);
      requestAnimationFrame(() => { title.current?.focus({ preventScroll: true }); panel.current?.scrollIntoView({ block: "nearest" }); });
    });
  };
  const left = back?.places.filter(({ name }) => !kept.includes(name)) ?? [];
  const follow = (names: string[], from: number, leaving = "") => doing(async () => {
    const order = names.map((_, step) => (from + step) % names.length);
    const at = order.find((index) => names[index] !== leaving && back?.places.some(({ name }) => name === names[index]));
    if (at === undefined) return leave();
    await reveal(back!.places.find(({ name }) => name === names[at])!, { names, at });
  });
  const start = () => {
    const names = back!.places.map(({ name }) => name);
    void follow(names, Math.max(0, names.indexOf(left[0]?.name ?? "")));
  };
  const say = (word: string, show: boolean) => doing(async () => {
    await (show ? post(`${path}/shown`, { word }) : remove(`${path}/shown`, { word }));
    await again();
  });
  const keep = () => {
    if (!going) return leave();
    const name = going.names[going.at]!;
    setKept((known) => [...known, name]);
    if (left.length <= 1) return leave();
    void follow(going.names, going.at + 1, name);
  };

  const list = (
    <>
      {back === null && <section className="aside-part"><h2>Names that come back</h2><p>These files were read before the studio counted them. Press a blue name to see what it hides.</p></section>}
      {back && back.places.length > 0 && (
        <section className="aside-part">
          <h2>Names that come back</h2>
          <p className="num">{plural(back.places.length, "name is", "names are")} in {back.least} conversations or more. They make {count(back.times)} of the {count(back.of)} replaced names. Films and places come back like this, and so do people in your team.</p>
          <Button ref={first} onClick={start} disabled={busy}>{left.length === 0 ? "Read them again" : left.length === back.places.length && report.shown.length === 0 ? "Read them one by one" : `Read the ${plural(left.length, "name")} left`}</Button>
        </section>
      )}
      {report.shown.length > 0 && (
        <section className="aside-part">
          <h2>Shown again by you</h2>
          <Table label="Shown again by you" least={240} columns={[{ label: "Name" }, { label: "", name: "Undo", width: 120, end: true }]}>
            {report.shown.map((word) => <Row key={word}><Cell>{word}</Cell><Cell end><PlainButton disabled={busy} aria-label={`Mask ${word} again`} onClick={() => void say(word, false)}>Mask again</PlainButton></Cell></Row>)}
          </Table>
        </section>
      )}
      {!seen && error && <p className="refusal" role="alert">{error}</p>}
    </>
  );
  const stuck = seen !== null && seen.free === 0;
  const others = seen ? seen.conversations - seen.free : 0;
  const view = seen && (
    <section ref={panel} className="turns" aria-label="What is masked">
      <div className="turns-head">
        <span className="quiet num" aria-live="polite">{going ? `Name ${going.at + 1} of ${going.names.length}` : "Behind this word"}</span>
        <span className="turns-tools">
          <Button onClick={leave}>Conversations</Button>
          {going && <Button disabled={busy || (back?.places.length ?? 0) < 2} onClick={() => void follow(going.names, going.at + 1, going.names[going.at])}>Next</Button>}
        </span>
      </div>
      <div>
        <h2 ref={title} className="behind" tabIndex={-1}>{seen.name}</h2>
        <p className="num">{open ? `Shown again in ${plural(seen.free, "conversation")}, ${plural(seen.changed, "time")}.` : `Masked as a person in ${plural(seen.conversations, "conversation")}, ${plural(seen.times, "time")}.`}</p>
      </div>
      {stuck ? <p>It stays masked: here {staying(seen)}.</p> : (
        <>
          <div>
            <p className="small quiet">{open ? "What shows again" : "What would show again"}</p>
            <ul className="seen-in">{seen.excerpts.map((pieces, index) => <li key={index}>{pieces.map((piece, place) => piece.kind ? <Hidden key={place} piece={piece} /> : piece.real ? <mark key={place} className="real-word">{piece.text}</mark> : piece.text)}</li>)}</ul>
          </div>
          {others > 0 && <p className="num">{open ? "It shows" : "It would show"} in {plural(seen.free, "conversation")}. In the {others === 1 ? "other one" : `${count(others)} others`}, it stays masked: there {staying(seen)}.</p>}
          <div className="choice" role="status">
            {open
              ? <><p>{seen.name} isn’t a person.</p><Button key="undo" ref={choice} disabled={busy} onClick={() => void say(seen.name, false)}>Undo</Button></>
              : <><Button key="show" ref={choice} disabled={busy} onClick={() => void say(seen.name, true)}>This isn’t a person</Button><Button disabled={busy} onClick={keep}>Keep it masked</Button></>}
          </div>
          <p className="small quiet">{open ? "The model can now learn this word and repeat it." : "If you show it, the model can learn this word and repeat it."} These conversations still stay on this Mac, and Claude never reads them.</p>
        </>
      )}
      {error && <p className="refusal" role="alert">{error}</p>}
    </section>
  );
  return { list, panel: view, look: (place: NamePlace) => void doing(() => reveal(place, null)) };
}
