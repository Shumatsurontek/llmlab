"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { Check } from "lucide-react";
import { DropdownMenu } from "radix-ui";
import { Suspense, useEffect, useRef } from "react";
import { Glyph, Tile, type GlyphName } from "@/components/glyph";
import { GamePages } from "@/components/game";
import { Panel, usePanel } from "@/components/saphira";
import { LiveThumb, Thumb } from "@/components/painting";
import { Tips } from "@/components/tips";
import { limitUsd, lower, percent, usd } from "@/lib/format";
import { versionOf } from "@/lib/now";
import { PREVIEW_BUILD } from "@/lib/preview";
import { useBenchmark, useGame, useStudio } from "@/lib/studio-context";
import type { PipelineSummary, Scoring, Studio } from "@/lib/types";
import { scoreOf } from "@/lib/verdict";

const TRAINING = "Training";
type Place = { href: string; name: string; glyph: GlyphName | "saphira" };
const JUDGE: Place = { href: "/judge/", name: "Judge", glyph: "check" };
const PLACES: Place[] = [
  { href: "/", name: "Home", glyph: "home" }, { href: "/saphira/", name: "Saphira", glyph: "saphira" }, { href: "/data/", name: "Data", glyph: "data" }, { href: "/training/", name: TRAINING, glyph: "training" },
  { href: "/evaluate/", name: "Answers", glyph: "answers" }, { href: "/benchmark/", name: "Benchmark", glyph: "benchmark" }, { href: "/models/", name: "Models", glyph: "models" },
];
/** The agents come from every use case, so they stand apart from the pages of one. */
const AGENTS = "/agents/";
/** What a game has: no judge, no answers in words, and no question to Saphira yet. */
const GAME_PLACES = ["Home", "Data", TRAINING, "Benchmark", "Models"];
const GAME_PATHS = ["/data", "/training", "/new", "/evaluate", "/judge", "/benchmark", "/models", "/saphira"];
const MOST_VERSIONS = 5;
const DRAFTS = ["/start", "/dataset", "/taken", "/traces"];
const STATES: Record<Scoring, string> = { scoring: "Scoring", "scored aside": "–", "not scored": "–", scored: "–" };

/** An empty studio opens on the ways to begin, so its home belongs to no use case. */
const isDrafting = (here: string, empty: boolean) => (empty && here === "/") || DRAFTS.some((path) => here.startsWith(path));

function ProjectMenu() {
  const { studio, project, game, elsewhere, empty, choose, off } = useStudio();
  const opened = game ?? project;
  const [ready, games] = [studio?.projects ?? [], studio?.games ?? []];
  const router = useRouter();
  const here = usePathname();
  const draft = isDrafting(here, empty);
  const noteOf = (id: string) => (elsewhere?.project !== id ? "" : elsewhere.status === "waiting" ? "Waiting for you" : "Running");
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger className="project" disabled={!opened}>
        <span><b>{draft ? "New use case" : opened?.name ?? "Studio"}</b>{off ? <span>Not running</span> : draft ? <span>Draft</span> : elsewhere && <span>{studio?.projects.find((entry) => entry.id === elsewhere.project)?.name} {elsewhere.status === "waiting" ? "waits" : "runs"}</span>}</span>
        <Glyph name="down" />
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content className="menu" align="start" sideOffset={4}>
          {[...ready, ...games].map((entry) => (
            <DropdownMenu.Item key={entry.id} className="menu-item" onSelect={() => { if (entry !== opened) { choose(entry.id); router.push("/"); } }}>
              <span>{entry.name}{noteOf(entry.id) && <span className="side-note">{noteOf(entry.id)}</span>}</span>{entry === opened && <Check size={14} aria-label="Open" />}
            </DropdownMenu.Item>
          ))}
          <DropdownMenu.Item className="menu-item" onSelect={() => router.push("/start/")}>New use case</DropdownMenu.Item>
          <DropdownMenu.Label className="menu-note">Start from a sentence, your own conversations or a Hugging Face dataset.</DropdownMenu.Label>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

/** The latest versions that took the test that decides, with their score, and the one in training. */
function Versions({ studio, live }: { studio: Studio; live: PipelineSummary | undefined }) {
  const { data } = useBenchmark();
  if (!data) return null;
  const trained = data.lines.filter((line) => line.kind === "trained").sort((a, b) => b.version! - a.version!);
  const now = live?.at === "train" && live.status === "running" ? live : undefined;
  const together = now?.group ? studio.pipelines.filter((run) => run.group === now.group && run.at === "train" && run.status === "running") : [];
  const training = (together.length > 0 ? together : now ? [now] : []).map((run) => ({ run, version: versionOf(data, run) })).sort((a, b) => b.version - a.version);
  if (trained.length === 0 && training.length === 0) return null;
  const tested = trained.filter((line) => line.state !== "scored aside");
  const shown = (tested.length > 0 ? tested : trained).slice(0, MOST_VERSIONS);
  const test = data.tests.find((entry) => entry.id === data.main_test)!;
  return (
    <>
      <h2 className="side-title">Versions, {lower(test.name)}</h2>
      <nav aria-label="Versions">
        {training.map(({ run, version }) => <Link key={run.id} className="place" data-version={version} href={`/run/?id=${run.id}`}><LiveThumb pipeline={run.id} loop={run.loop} version={version} beat={studio} />Version {version}<span className="num">Training</span></Link>)}
        {shown.map((line) => {
          const score = scoreOf(line, data.main_test, data.main_metric);
          return <Link key={line.train_job} className="place" data-version={line.version} href={`/models/?version=${line.version}`}><Thumb version={line} />{line.label}<span className="num">{score === undefined ? STATES[line.state ?? "not scored"] : percent(score)}</span></Link>;
        })}
        {trained.length > shown.length && <Link className="place" href="/models/">All {trained.length} versions</Link>}
      </nav>
    </>
  );
}

/** The version of a game, once it is in the studio. */
function GameVersions() {
  const { data } = useGame();
  if (data?.version.state !== "here" || !data.scores.trained) return null;
  return (
    <>
      <h2 className="side-title">Versions, {data.games} games</h2>
      <nav aria-label="Versions"><Link className="place" data-version={1} href="/models/">Version 1<span className="num">{percent(data.scores.trained.won / data.scores.trained.of)}</span></Link></nav>
    </>
  );
}

/** Always on screen, so that a copy is never taken for the studio itself. */
const Preview = () => <p className="preview" role="note"><strong>Preview, a copy of your data</strong> Claude, Modal and training are off. Your studio stays as it is.</p>;

/** One menu for the whole studio. Training opens the run in progress, when there is one. */
export function Shell({ children }: { children: React.ReactNode }) {
  const { studio, project, game, empty, off } = useStudio();
  const { data } = useBenchmark();
  const { open } = usePanel();
  const here = usePathname();
  const bar = useRef<HTMLElement>(null);
  const copy = PREVIEW_BUILD || studio?.preview;
  const live = studio?.pipelines.find((run) => run.status === "running") ?? studio?.pipelines.find((run) => run.status === "waiting");
  const inTraining = ["/training", "/run", "/new"].some((path) => here.startsWith(path));
  const marked = live !== undefined;
  const drafting = isDrafting(here, empty);
  const playing = game !== null && !drafting && (here === "/" || GAME_PATHS.some((path) => here.startsWith(path)));
  const places = drafting ? PLACES.slice(0, 2) : game ? PLACES.filter(({ name }) => GAME_PLACES.includes(name)) : project?.ruled ? [...PLACES.slice(0, 3), JUDGE, ...PLACES.slice(3)] : PLACES;
  const newest = Math.max(0, ...(data?.lines.map((line) => line.version ?? 0) ?? []));
  useEffect(() => { void document.fonts.ready.then(() => bar.current?.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest", inline: "center" })); }, [here, marked]);
  return (
    <div className="frame" data-panel={open ? "open" : undefined} data-preview={copy || undefined}>
      {copy && <Preview />}
      <a className="skip" href="#content">Skip to the content</a>
      <header className="side">
        <ProjectMenu />
        <nav aria-label="Project" ref={bar}>
          {places.map(({ href, name, glyph }) => {
            const training = name === TRAINING;
            return (
              <Link key={name} href={training && live && !inTraining ? `/run/?id=${live.id}` : href} className="place" aria-current={(training ? inTraining : href === "/" ? here === href : here.startsWith(href)) ? "page" : undefined}>
                <Tile name={glyph} />{name}{training && live && !off && <span className="dot" role="img" aria-label={live.status === "waiting" ? "Waiting for you" : "Running"} />}
              </Link>
            );
          })}
        </nav>
        {!drafting && <nav className="shared" aria-label="Every use case"><Link href={AGENTS} className="place" aria-current={here.startsWith(AGENTS) ? "page" : undefined}><Tile name="agents" />Agents</Link></nav>}
        {studio && !off && !drafting && (game ? <GameVersions /> : <Versions studio={studio} live={live} />)}
        <div className="side-end">
          {!drafting && <Link href="/start/" className="place"><Tile name="new" />New use case</Link>}
          {studio && !off && (
            <Link href="/settings/#modal" className="budget num">
              {studio.trainer === "fake" ? "Simulated" : "Modal"}, {usd(studio.budget.spent_usd)} of {limitUsd(studio.budget.limit_usd)}
              <div><i style={{ width: `${Math.min(100, (studio.budget.spent_usd / studio.budget.limit_usd) * 100)}%` }} /></div>
            </Link>
          )}
          <Link href="/settings/" className="place" aria-current={here === "/settings/" ? "page" : undefined}><Tile name="settings" />Settings</Link>
        </div>
      </header>
      <main key={game?.id ?? project?.id} id="content">{playing ? <Suspense><GamePages /></Suspense> : children}</main>
      <Panel latest={newest || undefined} />
      <Tips />
    </div>
  );
}
