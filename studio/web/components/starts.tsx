"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { SentenceBox } from "@/components/drafts";
import { Button, Notice, Tabs } from "@/components/kit";
import { DatasetPair, hrefOfDataset, hrefOfOwn } from "@/components/pairs";
import { AddFiles, useFiles } from "@/components/traces";
import { Trending } from "@/components/trending";
import { useStudio } from "@/lib/studio-context";
import type { ChosenDatasets } from "@/lib/types";
import { addressIn } from "@/lib/path";
import { useLoaded } from "@/lib/use-loaded";
import { useNarrow } from "@/lib/use-narrow";

type Children = { children?: React.ReactNode };

/** One box for every way in: words or an address for Hugging Face, a file, the person's conversations, or Claude. */
function Finder({ words }: { words: string }) {
  const router = useRouter();
  const narrow = useNarrow();
  const [typed, setTyped] = useState(words);
  const files = useFiles(undefined, (report) => router.push(hrefOfOwn(report.id)));
  const search = () => {
    const text = typed.trim();
    if (text) router.push(addressIn(text) ? hrefOfDataset(addressIn(text)) : `/dataset/?${new URLSearchParams({ q: text })}`);
  };
  return (
    <>
      {files.message}
      <form className="finder" role="search" onSubmit={(event) => { event.preventDefault(); search(); }}>
        <input name="text" autoComplete="off" autoFocus={words !== ""} maxLength={200} aria-label="Search for a dataset, or paste its address" placeholder={narrow ? "Search Hugging Face" : "Search Hugging Face, paste an address, or drop a file"} value={typed} onChange={(event) => setTyped(event.target.value)} />
        <div className="ways-in">
          <AddFiles look="plain" busy={files.reading} onFiles={files.add}>Add a file</AddFiles>
          <Link className="plain" href="/traces/">Use your conversations</Link>
          <Link className="plain" href="/start/?with=claude">Write examples with Claude</Link>
          <Button type="submit">Search</Button>
        </div>
      </form>
    </>
  );
}

/** The first page of a new use case: a way in, then real examples of what a model can learn. */
export function Starts({ words = "", goal = "", children }: Children & { words?: string; goal?: string }) {
  const { data, error, reload } = useLoaded<ChosenDatasets>("/datasets/chosen");
  const goals = data?.goals ?? [];
  const [picked, setPicked] = useState(goal);
  const open = goals.find((name) => name.toLowerCase() === picked.toLowerCase()) ?? goals[0] ?? "";
  const choose = (name: string) => {
    setPicked(name);
    const address = new URL(window.location.href);
    address.searchParams.set("goal", name.toLowerCase());
    window.history.replaceState(null, "", address);
  };
  return (
    <div className="bringing start">
      <h1 tabIndex={-1}>What should your model learn to do?</h1>
      <Finder words={words} />
      {error && <Notice tone="error" action={<Button onClick={() => void reload()}>Try again</Button>}>{error}</Notice>}
      {data && (
        <>
          <div className="goals"><Tabs label="What it learns to do" value={open} onChange={choose} options={goals.map((name) => ({ value: name, label: name }))} /><span className="quiet">Checked by the studio, with a real example</span></div>
          <ul className="pairs">{data.datasets.filter((entry) => entry.goal === open).map((entry) => <DatasetPair key={entry.dataset} entry={entry} />)}</ul>
        </>
      )}
      <Trending />
      {children}
    </div>
  );
}

/** A sentence, when there is nothing to learn from yet. */
export const WithClaude = ({ sentence, children }: Children & { sentence: string }) => (
  <div className="hello">
    <h2>What should your model learn to do?</h2>
    <SentenceBox start={sentence} focus />
    {children}
  </div>
);

/** The use cases that come with the studio, until the person has one of their own, and the known benchmarks for everybody. A game opens on its result: its question is already answered. */
export function Examples() {
  const { studio, choose } = useStudio();
  const router = useRouter();
  const open = (id: string, path: string) => { choose(id); router.push(path); };
  const columns = { "--starts": "148px minmax(0,1fr)" } as React.CSSProperties;
  const projects = studio?.projects ?? [];
  const goals = projects.filter((entry) => entry.is_goal);
  const examples = projects.some((entry) => entry.own) ? [] : [...projects.filter((entry) => !entry.is_goal).map((entry) => ({ ...entry, path: "/data/" })), ...(studio?.games ?? []).map((entry) => ({ ...entry, path: "/benchmark/" }))];
  return (
    <>
      {examples.length > 0 && <h3 className="or">Or look at an example</h3>}
      {examples.length > 0 && <div className="starts" style={columns}>{examples.map(({ id, name, goal, path }) => <button key={id} type="button" onClick={() => open(id, path)}><span>{name}</span><span>{goal}</span></button>)}</div>}
      {goals.length > 0 && <h3 className="or">Or try a known benchmark</h3>}
      {goals.length > 0 && <div className="starts" style={columns}><button type="button" onClick={() => router.push("/goals/")}><span>Known benchmarks</span><span>{goals.map((goal) => goal.name).join(", ")}. See if your model can gain on them.</span></button></div>}
    </>
  );
}
