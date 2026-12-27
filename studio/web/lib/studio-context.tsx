"use client";

import { usePathname } from "next/navigation";
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { get, messageOf, STUDIO_OFF } from "./api";
import { isScoring } from "./setups";
import type { Benchmark, GameEntry, GameResult, PipelineSummary, Project, Studio } from "./types";

type Read = { data: Benchmark | null; error: string };
type ReadBenchmark = Read & { reload: () => void };
type ReadGame = { data: GameResult | null; error: string; reload: () => Promise<void> };
/** `game` stands for `project` when the open use case is a game. `empty` is true until the person has a use case or a run of their own, and `picked` once they opened one. `studio.pipelines` holds the runs of the open use case. `elsewhere` holds a run in progress in another one. */
type Shared = {
  studio: Studio | null; project: Project | null; game: GameEntry | null; elsewhere: PipelineSummary | undefined; empty: boolean; picked: boolean; choose: (project: string) => void;
  off: boolean; error: string; reload: () => Promise<void>; benchmark: ReadBenchmark; played: ReadGame;
};

const NOTHING_READ: ReadBenchmark = { data: null, error: "", reload: () => {} };
const NOTHING_PLAYED: ReadGame = { data: null, error: "", reload: async () => {} };
const StudioContext = createContext<Shared>({ studio: null, project: null, game: null, elsewhere: undefined, empty: false, picked: false, choose: () => {}, off: false, error: "", reload: async () => {}, benchmark: NOTHING_READ, played: NOTHING_PLAYED });

const RETRY_MS = 3_000;
const WATCH_MS = 15_000;
const CHOSEN = "studio-use-case";
const inProgress = (run: PipelineSummary) => run.status === "running" || run.status === "waiting";

export function StudioProvider({ children }: { children: React.ReactNode }) {
  const [whole, setWhole] = useState<Studio | null>(null);
  const [error, setError] = useState("");
  const [off, setOff] = useState(false);
  const [chosen, setChosen] = useState("");
  const here = usePathname();
  const choose = useCallback((id: string) => { localStorage.setItem(CHOSEN, id); setChosen(id); }, []);
  useEffect(() => {
    const asked = new URLSearchParams(window.location.search).get("project");
    if (asked) choose(asked);
    else setChosen((known) => known || (localStorage.getItem(CHOSEN) ?? ""));
  }, [here, choose]);
  const reload = useCallback(async () => {
    try {
      setWhole(await get<Studio>("/studio"));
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
  const troubled = off || error !== "" || Boolean(whole?.trouble);
  const working = whole?.pipelines.some((run) => run.status === "running") ?? false;
  useEffect(() => {
    if (!troubled && !working) return;
    const timer = window.setInterval(() => void reload(), troubled ? RETRY_MS : WATCH_MS);
    return () => window.clearInterval(timer);
  }, [troubled, working, reload]);

  const game = whole?.games.find((entry) => entry.id === chosen) ?? null;
  const project = game ? null : whole?.projects.find((entry) => entry.id === chosen) ?? whole?.projects[0] ?? null;
  const id = game?.id ?? project?.id;
  const picked = id !== undefined && id === chosen;
  const studio = useMemo(() => whole && { ...whole, pipelines: whole.pipelines.filter((run) => run.project === id) }, [whole, id]);
  const playing = game?.id;
  const elsewhere = whole?.pipelines.find((run) => run.project !== id && inProgress(run));
  const empty = whole !== null && whole.pipelines.length === 0 && !whole.projects.some((entry) => entry.own);
  const moved = studio?.pipelines.map((run) => [run.id, run.status, run.loop, run.at, run.score].join()).join(" ");
  const [benchmark, setBenchmark] = useState<Read & { of: string }>({ data: null, error: "", of: "" });
  const [asked, setAsked] = useState(0);
  const readAgain = useCallback(() => setAsked((times) => times + 1), []);
  useEffect(() => {
    if (!id || playing || off) return;
    let current = true;
    get<Benchmark>(`/projects/${id}/benchmark`)
      .then((data) => current && setBenchmark({ data, error: "", of: id }))
      .catch((problem) => current && setBenchmark((known) => ({ data: known.of === id ? known.data : null, error: messageOf(problem), of: id })));
    return () => { current = false; };
  }, [id, playing, moved, asked, off]);
  const scoring = Object.values(benchmark.data?.others ?? {}).some(isScoring);
  useEffect(() => {
    if (!scoring || off) return;
    const timer = window.setInterval(readAgain, WATCH_MS);
    return () => window.clearInterval(timer);
  }, [scoring, off, readAgain]);
  const [played, setPlayed] = useState<Omit<ReadGame, "reload">>(NOTHING_PLAYED);
  const readGame = useCallback(async () => {
    if (!playing) return;
    try {
      setPlayed({ data: await get<GameResult>(`/games/${playing}`), error: "" });
    } catch (problem) {
      setPlayed({ data: null, error: messageOf(problem) });
    }
  }, [playing]);
  useEffect(() => { if (!off) void readGame(); }, [readGame, off]);
  return <StudioContext.Provider value={{ studio, project, game, elsewhere, empty, picked, choose, off, error, reload, benchmark: { ...(benchmark.of === id ? benchmark : NOTHING_READ), reload: readAgain }, played: { ...played, reload: readGame } }}>{children}</StudioContext.Provider>;
}

export const useStudio = () => useContext(StudioContext);
/** The scores of every version. The sidebar shows them on each page, so they are read once for all. */
export const useBenchmark = () => useContext(StudioContext).benchmark;

/** The result of the open game, read once for the page and the sidebar. */
export const useGame = () => useContext(StudioContext).played;

const NO_TOPICS: Record<string, string> = {};
/** The short name of each type of message in the open use case. */
export const useTopics = (): Record<string, string> => useContext(StudioContext).project?.topics ?? NO_TOPICS;
