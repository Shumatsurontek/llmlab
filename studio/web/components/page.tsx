"use client";

import Link from "next/link";
import { createContext, useContext, useEffect, useRef, useState } from "react";
import { Glyph } from "@/components/glyph";
import { Button, Code, Notice } from "@/components/kit";
import { CallSaphira } from "@/components/saphira";
import { useStudio } from "@/lib/studio-context";

/** What the whole studio has to say, whichever page is open. */
export function Messages({ whenOff }: { whenOff?: string }) {
  const { studio, game, off, error, reload } = useStudio();
  return (
    <>
      {off ? <Notice tone="error" action={<Button onClick={() => void reload()}>Try again</Button>}>The studio is not running. Start it again with <Code>make start</Code>.{whenOff && ` ${whenOff}`}</Notice> : (error || studio?.trouble) && <Notice tone="error">{error || studio?.trouble}</Notice>}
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

/** Which top a page has. An import writes its own title below its way back, so it has none of these. */
const topOf = ({ back, named, tabs, total }: Frame) => (back ? undefined : named ? "named" : tabs ? "tabs" : total !== undefined ? "total" : "alone");

type Frame = { back?: { href: string; label: string }; named?: boolean; total?: React.ReactNode; tabs?: React.ReactNode; actions?: React.ReactNode; band?: React.ReactNode; notices?: React.ReactNode; whenOff?: string; children?: React.ReactNode };
/** The tabs and the actions on one row, then what the page says. The side bar already names the place, so its name shows only where no sentence follows, or when it is the user's own (`named`). With `back`, the page writes its own title below. */
export function Page({ title, back, named, total, tabs, actions, band, notices, whenOff, children }: Frame & { title: string }) {
  const { mark, stuck } = useStuck(total !== undefined);
  return (
    <>
      {band}
      <div className="head" data-top={topOf({ back, named, tabs, total })} data-stuck={stuck || undefined}>{back ? <Link className="plain back" href={back.href}><Glyph name="left" />{back.label}</Link> : <h1 tabIndex={-1}>{title}</h1>}{tabs}{total && <p className="total num" aria-live="polite">{total}</p>}<CallSaphira />{actions}</div>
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
