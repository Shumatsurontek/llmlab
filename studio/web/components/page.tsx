"use client";

import { createContext, useContext } from "react";
import { Button, Code, Notice } from "@/components/kit";
import { CallSaphira } from "@/components/saphira";
import { useStudio } from "@/lib/studio-context";

/** What the whole studio has to say, whichever page is open. */
export function Messages({ whenOff }: { whenOff?: string }) {
  const { studio, off, error, reload } = useStudio();
  return (
    <>
      {off ? <Notice tone="error" action={<Button onClick={() => void reload()}>Try again</Button>}>The studio is not running. Start it again with <Code>studio/start</Code>.{whenOff && ` ${whenOff}`}</Notice> : (error || studio?.trouble) && <Notice tone="error">{error || studio?.trouble}</Notice>}
      {studio?.trainer === "fake" && <Notice tone="quiet">Simulation. No model is trained, and every answer and score is made up.</Notice>}
    </>
  );
}

type Frame = { tabs?: React.ReactNode; actions?: React.ReactNode; band?: React.ReactNode; notices?: React.ReactNode; whenOff?: string; children?: React.ReactNode };
/** The place, its tabs and its actions on one row, then what the page says. */
export function Page({ title, tabs, actions, band, notices, whenOff, children }: Frame & { title: string }) {
  return (
    <>
      {band}
      <div className="head"><h1 tabIndex={-1}>{title}</h1>{tabs}<CallSaphira />{actions}</div>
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
