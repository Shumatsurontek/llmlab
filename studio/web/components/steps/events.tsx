"use client";

import { Fold } from "@/components/kit";
import type { RunEvent, StepName } from "@/lib/types";

export function eventsOf<K extends RunEvent["type"]>(events: RunEvent[], loop: number, step: StepName, type: K) {
  return events.filter((event) => event.loop === loop && event.step === step && event.type === type) as Extract<RunEvent, { type: K }>[];
}

const FIRST_PHASES = ["Starting the machine", "Loading the tools"];

const startOf = (events: RunEvent[]) => events.findLastIndex((event) => event.type === "phase" && FIRST_PHASES.includes(event.payload.name));
const reachedBy = (event: RunEvent) => (event.type === "metric" || event.type === "sample" || event.type === "checkpoint" ? event.payload.step : 0);

/** The events of the training on the page. One that started again from step 1 draws a clean curve. One that goes on from a
 *  checkpoint keeps what came before that step, and its time and its cost add up. A job that Modal moved counts from its first machine already. */
export function sinceLastStart(events: RunEvent[], loop: number, step: StepName): RunEvent[] {
  let left = events.filter((event) => event.loop === loop && event.step === step);
  const attempts: RunEvent[][] = [];
  for (;;) {
    const start = Math.max(0, startOf(left));
    const attempt = left.slice(start);
    attempts.unshift(attempt);
    left = left.slice(0, start);
    if (left.length === 0 || !attempt.some((event) => event.type === "resumed")) break;
  }
  return attempts.reduce((before, attempt) => {
    const from = attempt.find((event) => event.type === "resumed")?.payload as { step: number } | undefined;
    if (!from) return attempt;
    const moved = before.at(-1)?.type === "moved";
    const last = moved ? undefined : before.findLast((event) => "elapsed" in event.payload)?.payload as { elapsed: number; usd: number } | undefined;
    const kept = before.filter((event) => reachedBy(event) <= from.step);
    const later = attempt.map((event) => (last && "elapsed" in event.payload ? { ...event, payload: { ...event.payload, elapsed: event.payload.elapsed! + last.elapsed, usd: event.payload.usd! + last.usd } } as RunEvent : event));
    return [...kept, ...later];
  }, [] as RunEvent[]);
}

/** The step that a stopped training would go on from, or 0. */
export const savedAt = (events: RunEvent[], loop: number) => eventsOf(sinceLastStart(events, loop, "train"), loop, "train", "checkpoint").at(-1)?.payload.step ?? 0;

function lineOf(event: RunEvent): string {
  if (event.type === "log") return event.payload.line;
  if (event.type === "phase") return event.payload.name;
  if (event.type === "moved") return "Modal moved it to another machine";
  if (event.type === "checkpoint") return `Saved at step ${event.payload.step}`;
  if (event.type === "connection") return event.payload.online ? "The machine answers again" : `The machine does not answer: ${event.payload.detail}`;
  return "";
}

export function Logs({ events, loop, step, title = "Log", children }: { events: RunEvent[]; loop: number; step: StepName; title?: string; children?: React.ReactNode }) {
  const lines = events.filter((event) => event.loop === loop && event.step === step && lineOf(event));
  if (lines.length === 0) return null;
  return (
    <Fold title={title}>
      {children}
      <pre className="log" tabIndex={0}>{lines.map((event) => `${new Date(event.at).toLocaleTimeString("en-GB")}  ${lineOf(event)}`).join("\n")}</pre>
    </Fold>
  );
}
