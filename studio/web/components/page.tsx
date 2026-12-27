"use client";

import { createContext, useContext, useEffect, useRef, useState } from "react";
import { Button, Code, Notice } from "@/components/kit";
import { CallSaphira } from "@/components/saphira";
import { useStudio } from "@/lib/studio-context";

/** What the whole studio has to say, whichever page is open. */
export function Messages({ whenOff }: { whenOff?: string }) {
  const { studio, game, off, error, reload } = useStudio();
  return (
    <>
      {off ? <Notice tone="error" action={<Button onClick={() => void reload()}>Try again</Button>}>The studio is not running. Start it again with <Code>studio/start</Code>.{whenOff && ` ${whenOff}`}</Notice> : (error || studio?.trouble) && <Notice tone="error">{error || studio?.trouble}</Notice>}
      {studio?.trainer === "fake" && !game && <Notice tone="quiet">Simulation. No model is trained, and every answer and score is made up.</Notice>}
    </>
  );
}

/** True once the sentence of the page has left the screen: the bar then follows, with the total. */
function useStuck(watch: boolean) {
  const mark = useRef<HTMLSpanElement>(null);
  const [stuck, setStuck] = useState(false);
  useEffect(() => {
    if (!watch) return;
    const watcher = new IntersectionObserver(([seen]) => setStuck(!seen!.isIntersecting));
    watcher.observe(mark.current!);
    return () => watcher.disconnect();
  }, [watch]);
  return { mark, stuck };
}

type Frame = { total?: React.ReactNode; tabs?: React.ReactNode; actions?: React.ReactNode; band?: React.ReactNode; notices?: React.ReactNode; whenOff?: string; children?: React.ReactNode };
/** The place, its tabs and its actions on one row, then what the page says. */
export function Page({ title, total, tabs, actions, band, notices, whenOff, children }: Frame & { title: string }) {
  const { mark, stuck } = useStuck(total !== undefined);
  return (
    <>
      {band}
      <div className="head" data-stuck={stuck || undefined}><h1 tabIndex={-1}>{title}</h1>{tabs}{total && <p className="total num" aria-live="polite">{total}</p>}<CallSaphira />{actions}</div>
      {total !== undefined && <span ref={mark} aria-hidden />}
      <Messages whenOff={whenOff} />
      {notices}
      {children}
    </>
  );
}

type RunFrame = { tabs: React.ReactNode; notices: React.ReactNode; inside: React.ReactNode; actions: React.ReactNode };
export const RunFrameContext = createContext<RunFrame>({ tabs: null, notices: null, inside: null, actions: null });

/** A step of a run: the run brings the parts, its messages and the Stop button, the step adds its own actions. */
export function StepPage({ actions, band, alone, children }: Pick<Frame, "actions" | "band" | "children"> & { alone?: boolean }) {
  const run = useContext(RunFrameContext);
  return <Page title="Training" whenOff="A training or a scoring in progress continues without it." band={band} tabs={run.tabs} actions={<>{run.actions}{actions}</>} notices={<>{run.notices}{!alone && run.inside}</>}>{children}</Page>;
}
