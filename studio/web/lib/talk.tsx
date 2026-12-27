"use client";

import { usePathname } from "next/navigation";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { get, messageOf, post } from "./api";
import { type Dropped, type Failure, useReading } from "./reading";
import { useStudio } from "./studio-context";
import type { Talk, TalkTurn, TraceReport } from "./types";

const FOLLOW_MS = 1_000;
const NONE: Talk = { id: null, answering: null, turns: [], earlier: [], busy: false };
const keyOf = (project: string) => `studio-talk-${project}`;
const PAGES: [string, string][] = [["/data", "data"], ["/training", "training"], ["/run", "training"], ["/new", "training"], ["/evaluate", "answers"], ["/benchmark", "benchmark"], ["/models/inside/activations", "activations"], ["/models/inside", "inside"], ["/models", "models"], ["/settings", "settings"], ["/saphira", "saphira"], ["/traces", "traces"]];

type Shared = {
  talk: Talk; ready: boolean; working: boolean; error: string; draft: string; model: string; cost: number; full: boolean;
  write: (text: string) => void; choose: (model: string) => void; send: (text: string, fresh?: boolean) => void; stop: () => void; open: (id: string | null) => void;
  panel: boolean; setPanel: (open: boolean) => void;
  files: { add: (files: File[], fresh?: boolean) => void; now: string; dropped: Dropped[]; failure: Failure | null };
};
const TalkContext = createContext<Shared | null>(null);

/** One conversation for the whole studio: the page and the panel show the same one, and it goes on when the page changes. */
export function TalkProvider({ children }: { children: React.ReactNode }) {
  const { studio, project, off, reload } = useStudio();
  const here = usePathname();
  const [talk, setTalk] = useState<Talk>(NONE);
  const [ready, setReady] = useState(false);
  const [asking, setAsking] = useState<TalkTurn | null>(null);
  const [error, setError] = useState("");
  const [draft, write] = useState("");
  const [picked, choose] = useState("");
  const [panel, setPanel] = useState(false);
  const id = project?.id;
  const path = id ? `/projects/${id}/talk` : "";

  const show = useCallback((found: Talk) => {
    setTalk(found);
    setReady(true);
    if (id && found.id) localStorage.setItem(keyOf(id), found.id);
  }, [id]);
  const read = useCallback((wanted: string | null) => get<Talk>(wanted ? `${path}?talk=${wanted}` : path), [path]);
  useEffect(() => {
    if (!id || off) return;
    let current = true;
    setTalk(NONE);
    setReady(false);
    setError("");
    const last = localStorage.getItem(keyOf(id));
    read(last).catch(() => read(null)).then((found) => current && show(found)).catch((problem) => current && setError(messageOf(problem)));
    return () => { current = false; };
  }, [id, off, read, show]);

  const following = asking !== null || talk.answering !== null;
  useEffect(() => {
    if (!following || off) return;
    let current = true;
    const timer = window.setInterval(() => {
      read(talk.id).then((found) => (found.answering && found.answering !== found.id ? read(found.answering) : found)).then((found) => current && show(found)).catch(() => {});
    }, FOLLOW_MS);
    return () => { current = false; window.clearInterval(timer); };
  }, [following, off, talk.id, read, show]);

  const claude = studio?.claude;
  const model = picked || studio?.claude_models[0] || "";
  const cost = claude?.ask_usd[model] ?? 0;
  const full = claude !== undefined && cost > claude.left_usd + 1e-9;
  const running = studio?.pipelines.find((run) => run.status === "running");
  const send = useCallback((text: string, fresh = false) => {
    const question = text.trim();
    if (!question || !path) return;
    const known = fresh ? null : talk.id;
    if (fresh) setTalk((before) => ({ ...before, id: null, turns: [] }));
    setAsking({ id: "asking", question, status: "open", error: "", model, cost_usd: 0, sent: "", created_at: "", looked: [], notes: [], about: {}, answer: null, button: null });
    setError("");
    write("");
    const page = PAGES.find(([start]) => here.startsWith(start))?.[1] ?? "home";
    const address = new URLSearchParams(window.location.search);
    const version = page === "models" || page === "inside" || page === "activations" ? Number(address.get("version")) || null : null;
    const message = page === "activations" ? address.get("message") : null;
    post<Talk>(path, { talk: known, question, about: { page, version, message, in_training: running?.at === "train" }, model, max_usd: cost })
      .then(show)
      .catch((problem) => { setError(messageOf(problem)); write(question); })
      .finally(() => { setAsking(null); void reload(); });
  }, [path, talk.id, model, cost, here, running, show, reload]);
  const known = useRef<string | null>(null);
  useEffect(() => { known.current = talk.id; }, [talk.id]);
  const answered = useCallback(async (report: TraceReport) => show(await post<Talk>(`${path}/files`, { talk: known.current, drop: report.id })), [path, show]);
  const { add, now, files: dropped, failure, forget } = useReading(undefined, answered);
  const files = useMemo(() => ({
    now, dropped, failure,
    add: (given: File[], fresh = false) => {
      if (fresh) { known.current = null; setTalk((before) => ({ ...before, id: null, turns: [] })); }
      add(given);
    },
  }), [add, now, dropped, failure]);
  const stop = useCallback(() => void post(`${path}/stop`).catch((problem) => setError(messageOf(problem))), [path]);
  const open = useCallback((wanted: string | null) => {
    setError("");
    forget();
    if (wanted) return void read(wanted).then(show).catch((problem) => setError(messageOf(problem)));
    if (id) localStorage.removeItem(keyOf(id));
    setTalk((known) => ({ ...known, id: null, turns: [] }));
  }, [id, read, show, forget]);

  const shown = useMemo(() => (asking && !talk.turns.some((turn) => turn.status === "open") ? { ...talk, turns: [...talk.turns, asking] } : talk), [asking, talk]);
  return <TalkContext.Provider value={{ talk: shown, ready, working: following, error, draft, model, cost, full, write, choose, send, stop, open, panel, setPanel, files }}>{children}</TalkContext.Provider>;
}

export function useTalk(): Shared {
  const shared = useContext(TalkContext);
  if (!shared) throw new Error("useTalk needs a TalkProvider around it");
  return shared;
}
