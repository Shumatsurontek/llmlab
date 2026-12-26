"use client";

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { get, messageOf, STUDIO_OFF } from "./api";
import type { Benchmark, Studio } from "./types";

type Read = { data: Benchmark | null; error: string };
type Shared = { studio: Studio | null; off: boolean; error: string; reload: () => Promise<void>; benchmark: Read };

const StudioContext = createContext<Shared>({ studio: null, off: false, error: "", reload: async () => {}, benchmark: { data: null, error: "" } });

const RETRY_MS = 3_000;
const WATCH_MS = 15_000;

export function StudioProvider({ children }: { children: React.ReactNode }) {
  const [studio, setStudio] = useState<Studio | null>(null);
  const [error, setError] = useState("");
  const [off, setOff] = useState(false);
  const reload = useCallback(async () => {
    try {
      setStudio(await get<Studio>("/studio"));
      setError("");
      setOff(false);
    } catch (problem) {
      setError(messageOf(problem));
    }
  }, []);
  useEffect(() => void reload(), [reload]);
  useEffect(() => {
    const lost = () => setOff(true);
    window.addEventListener(STUDIO_OFF, lost);
    return () => window.removeEventListener(STUDIO_OFF, lost);
  }, []);
  const troubled = off || error !== "" || Boolean(studio?.trouble);
  const working = studio?.pipelines.some((run) => run.status === "running") ?? false;
  useEffect(() => {
    if (!troubled && !working) return;
    const timer = window.setInterval(() => void reload(), troubled ? RETRY_MS : WATCH_MS);
    return () => window.clearInterval(timer);
  }, [troubled, working, reload]);
  const project = studio?.projects[0]?.id;
  const moved = studio?.pipelines.map((run) => [run.id, run.status, run.loop, run.at, run.score].join()).join(" ");
  const [benchmark, setBenchmark] = useState<Read>({ data: null, error: "" });
  useEffect(() => {
    if (!project || off) return;
    let current = true;
    get<Benchmark>(`/projects/${project}/benchmark`)
      .then((data) => current && setBenchmark({ data, error: "" }))
      .catch((problem) => current && setBenchmark((known) => ({ ...known, error: messageOf(problem) })));
    return () => { current = false; };
  }, [project, moved, off]);
  return <StudioContext.Provider value={{ studio, off, error, reload, benchmark }}>{children}</StudioContext.Provider>;
}

export const useStudio = () => useContext(StudioContext);
/** The scores of every version. The sidebar shows them on each page, so they are read once for all. */
export const useBenchmark = () => useContext(StudioContext).benchmark;

const NO_TOPICS: Record<string, string> = {};
/** The short name of each type of message in a project. */
export function useTopics(project: string): Record<string, string> {
  const { studio } = useStudio();
  return studio?.projects.find((entry) => entry.id === project)?.topics ?? NO_TOPICS;
}
