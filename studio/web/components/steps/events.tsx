"use client";

import { Fold } from "@/components/kit";
import type { RunEvent, StepName } from "@/lib/types";

export function eventsOf<K extends RunEvent["type"]>(events: RunEvent[], loop: number, step: StepName, type: K) {
  return events.filter((event) => event.loop === loop && event.step === step && event.type === type) as Extract<RunEvent, { type: K }>[];
}

const FIRST_PHASES = ["Starting the machine", "Loading the tools"];

/** Only the events after the last start of the step, so that a second attempt draws a clean curve. */
export function sinceLastStart(events: RunEvent[], loop: number, step: StepName): RunEvent[] {
  const own = events.filter((event) => event.loop === loop && event.step === step);
  const start = own.findLastIndex((event) => event.type === "phase" && FIRST_PHASES.includes(event.payload.name));
  return start < 0 ? own : own.slice(start);
}

function lineOf(event: RunEvent): string {
  if (event.type === "log") return event.payload.line;
  if (event.type === "phase") return event.payload.name;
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
