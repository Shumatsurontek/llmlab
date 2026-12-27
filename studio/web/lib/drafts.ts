"use client";

import { useCallback, useEffect, useState } from "react";
import { get, messageOf, post } from "./api";
import { useStudio } from "./studio-context";
import type { Draft } from "./types";

const FOLLOW_MS = 1_000;
const NUMBERS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];
export const inWords = (value: number) => NUMBERS[value] ?? String(value);
export const working = (draft: Draft) => draft.state === "proposing" || draft.job !== "";
export const hrefOf = (id: string, part = "") => `/start/?draft=${id}${part && `&part=${part}`}`;

/** set_light(room: kitchen, percent: 0), for a call written in JSON. Any other answer stays as it is. */
export function readable(answer: string): string {
  if (!answer.startsWith("{")) return answer;
  const call = JSON.parse(answer) as { tool: string; arguments: Record<string, unknown> };
  return `${call.tool}(${Object.entries(call.arguments).map(([name, value]) => `${name}: ${typeof value === "string" ? value : JSON.stringify(value)}`).join(", ")})`;
}

/** One draft, read again while Claude works on it. `act` sends a change and shows what the studio kept. */
export function useDraft(id: string) {
  const { off, reload: refresh } = useStudio();
  const [draft, setDraft] = useState<Draft | null>(null);
  const [error, setError] = useState("");
  const path = `/drafts/${id}`;
  const read = useCallback(() => get<Draft>(path).then((found) => { setDraft(found); setError(""); }).catch((problem) => setError(messageOf(problem))), [path]);
  useEffect(() => { if (!off) void read(); }, [off, read]);
  const busy = draft !== null && working(draft);
  useEffect(() => {
    if (!busy || off) return;
    const timer = window.setInterval(() => void read(), FOLLOW_MS);
    return () => { window.clearInterval(timer); void refresh(); };
  }, [busy, off, read, refresh]);
  const act = useCallback(async (action: string, body: unknown = {}) => {
    setError("");
    try {
      setDraft(await post<Draft>(`${path}/${action}`, body));
      return true;
    } catch (problem) {
      setError(messageOf(problem));
      return false;
    }
  }, [path]);
  return { draft, error, act, busy };
}
export type Desk = ReturnType<typeof useDraft>;
