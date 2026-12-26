"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Check } from "lucide-react";
import { DropdownMenu } from "radix-ui";
import { useEffect, useRef } from "react";
import { Glyph, Tile, type GlyphName } from "@/components/glyph";
import { LiveThumb, Thumb } from "@/components/painting";
import { Tips } from "@/components/tips";
import { limitUsd, lower, percent, usd } from "@/lib/format";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { PipelineSummary, Scoring, Studio } from "@/lib/types";
import { scoreOf } from "@/lib/verdict";

const TRAINING = "Training";
const PLACES: { href: string; name: string; glyph: GlyphName }[] = [
  { href: "/", name: "Home", glyph: "home" }, { href: "/data/", name: "Data", glyph: "data" }, { href: "/training/", name: TRAINING, glyph: "training" },
  { href: "/evaluate/", name: "Answers", glyph: "answers" }, { href: "/benchmark/", name: "Benchmark", glyph: "benchmark" }, { href: "/models/", name: "Models", glyph: "models" },
];
const MOST_VERSIONS = 5;
const STATES: Record<Scoring, string> = { scoring: "Scoring", "scored aside": "–", "not scored": "–", scored: "–" };

function ProjectMenu({ studio, off }: { studio: Studio | null; off: boolean }) {
  const project = studio?.projects[0];
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger className="project" disabled={!project}>
        <span><b>{project?.name ?? "Studio"}</b>{off && <span>Not running</span>}</span>
        <Glyph name="down" />
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content className="menu" align="start" sideOffset={4}>
          {studio?.projects.map((entry) => <DropdownMenu.Item key={entry.id} className="menu-item">{entry.name}{entry === project && <Check size={14} aria-label="Open" />}</DropdownMenu.Item>)}
          <DropdownMenu.Label className="menu-note">A project is a folder in studio/projects, with its rules, prompt, tests and score.</DropdownMenu.Label>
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
  const training = live?.at === "train" && live.status === "running" ? live : undefined;
  if (trained.length === 0 && !training) return null;
  const tested = trained.filter((line) => line.state !== "scored aside");
  const shown = (tested.length > 0 ? tested : trained).slice(0, MOST_VERSIONS);
  const test = data.tests.find((entry) => entry.id === data.main_test)!;
  const next = (trained[0]?.version ?? 0) + 1;
  return (
    <>
      <h2 className="side-title">Versions, {lower(test.name)}</h2>
      <nav aria-label="Versions">
        {training && <Link className="place" data-version={next} href={`/run/?id=${training.id}`}><LiveThumb pipeline={training.id} loop={training.loop} version={next} beat={studio} />Version {next}<span className="num">Training</span></Link>}
        {shown.map((line) => {
          const score = scoreOf(line, data.main_test, data.main_metric);
          return <Link key={line.train_job} className="place" data-version={line.version} href={`/models/?version=${line.version}`}><Thumb version={line} />{line.label}<span className="num">{score === undefined ? STATES[line.state ?? "not scored"] : percent(score)}</span></Link>;
        })}
        {trained.length > shown.length && <Link className="place" href="/models/">All {trained.length} versions</Link>}
      </nav>
    </>
  );
}

/** One menu for the whole studio. Training opens the run in progress, when there is one. */
export function Shell({ children }: { children: React.ReactNode }) {
  const { studio, off } = useStudio();
  const here = usePathname();
  const places = useRef<HTMLElement>(null);
  const live = studio?.pipelines.find((run) => run.status === "running") ?? studio?.pipelines.find((run) => run.status === "waiting");
  const inTraining = ["/training", "/run", "/new"].some((path) => here.startsWith(path));
  const marked = live !== undefined;
  useEffect(() => { void document.fonts.ready.then(() => places.current?.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest", inline: "center" })); }, [here, marked]);
  return (
    <div className="frame">
      <a className="skip" href="#content">Skip to the content</a>
      <header className="side">
        <ProjectMenu studio={studio} off={off} />
        <nav aria-label="Project" ref={places}>
          {PLACES.map(({ href, name, glyph }) => {
            const training = name === TRAINING;
            return (
              <Link key={name} href={training && live && !inTraining ? `/run/?id=${live.id}` : href} className="place" aria-current={(training ? inTraining : here === href) ? "page" : undefined}>
                <Tile name={glyph} />{name}{training && live && !off && <span className="dot" role="img" aria-label={live.status === "waiting" ? "Waiting for you" : "Running"} />}
              </Link>
            );
          })}
        </nav>
        {studio && !off && <Versions studio={studio} live={live} />}
        <div className="side-end">
          {studio && !off && (
            <Link href="/settings/#modal" className="budget num">
              {studio.trainer === "fake" ? "Simulated" : "Modal"}, {usd(studio.budget.spent_usd)} of {limitUsd(studio.budget.limit_usd)}
              <div><i style={{ width: `${Math.min(100, (studio.budget.spent_usd / studio.budget.limit_usd) * 100)}%` }} /></div>
            </Link>
          )}
          <Link href="/settings/" className="place" aria-current={here === "/settings/" ? "page" : undefined}><Tile name="settings" />Settings</Link>
        </div>
      </header>
      <main id="content">{children}</main>
      <Tips />
    </div>
  );
}
