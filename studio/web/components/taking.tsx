"use client";

import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/kit";
import { Messages } from "@/components/page";
import { get, messageOf, post, postLast } from "@/lib/api";
import { count } from "@/lib/format";
import type { ColumnsChosen, RowsKept, TraceReport } from "@/lib/types";

export type Asked = { dataset: string; config: string; split: string; chosen: ColumnsChosen; rows: number; labels: string[] | null; chosen_rows: RowsKept | null };
type Far = { done: number; of: number };
const LOOK_MS = 600;
export const READING = "Reading the examples";

/** Takes a dataset, says how far it is, and stops it. Leaving the page stops it too. Nothing is kept before the end. */
export function useTaking(done: (made: string) => void) {
  const [now, setNow] = useState<(Far & { ticket: string }) | null>(null);
  const [failed, setFailed] = useState<(Far & { error: string; again: () => void }) | null>(null);
  const [far, current] = [useRef<Far>({ done: 0, of: 0 }), useRef("")];
  const ticket = now?.ticket;
  useEffect(() => {
    if (!ticket) return;
    const timer = window.setInterval(() => {
      get<Far>(`/datasets/taking?ticket=${ticket}`).then((told) => {
        if (current.current !== ticket) return;
        far.current = told;
        setNow((known) => (known ? { ...known, ...told } : known));
      }).catch(() => {});
    }, LOOK_MS);
    return () => window.clearInterval(timer);
  }, [ticket, current, far]);
  useEffect(() => {
    const leave = () => {
      if (current.current) postLast("/datasets/taking/stop", { ticket: current.current });
      current.current = "";
    };
    window.addEventListener("pagehide", leave);
    return () => { window.removeEventListener("pagehide", leave); leave(); };
  }, [current]);
  const take = (asked: Asked) => {
    const own = crypto.randomUUID();
    current.current = own;
    far.current = { done: 0, of: 0 };
    setFailed(null);
    setNow({ ticket: own, done: 0, of: 0 });
    post<TraceReport>("/datasets/import", { ...asked, ticket: own })
      .then((report) => {
        if (current.current !== own) return;
        current.current = "";
        done(report.id);
      })
      .catch((problem) => {
        if (current.current !== own) return;
        setNow(null);
        setFailed({ ...far.current, error: messageOf(problem), again: () => take(asked) });
      });
  };
  const stop = () => {
    const own = current.current;
    current.current = "";
    setNow(null);
    void post("/datasets/taking/stop", { ticket: own }).catch(() => {});
  };
  return { now, failed, take, stop, forget: () => setFailed(null) };
}

const sentence = (text: string) => (/[.!?…]$/.test(text) ? text : `${text}.`);
const partsRead = ({ done, of }: Far) => (of > 1 ? `${count(done)} of its ${count(of)} parts` : "");

export const Taking = ({ done, of, onStop }: Far & { onStop: () => void }) => (
  <div className="bringing taken">
    <Messages />
    <div className="look"><h1 className="big" tabIndex={-1}>{READING}</h1><p className="fit num" role="status">{partsRead({ done, of }) || "Hugging Face sends them to this Mac."}</p></div>
    <div className="answers-view"><div className="hills" aria-hidden /><div className="read-bar" role="progressbar" aria-valuemin={0} aria-valuemax={of || undefined} aria-valuenow={of ? done : undefined} aria-label="Parts read"><i style={{ width: `${of ? (100 * done) / of : 0}%` }} /></div></div>
    <p className="taken-end"><Button onClick={onStop}>Stop</Button></p>
  </div>
);

export const NotTaken = ({ done, of, error, again, onBack }: Far & { error: string; again: () => void; onBack: () => void }) => (
  <div className="bringing taken">
    <Messages />
    <div className="look"><h1 className="big" tabIndex={-1}>The examples were not taken</h1><p className="fit" role="alert">{sentence(error)} {partsRead({ done, of }) && `It had read ${partsRead({ done, of })}. `}Nothing was kept.</p></div>
    <p className="taken-end"><Button onClick={onBack}>Back to the dataset</Button><Button kind="main" onClick={again}>Try again</Button></p>
  </div>
);
