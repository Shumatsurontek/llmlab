"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { TO_START } from "@/components/bringing";
import { USUAL, writingCost } from "@/components/drafts";
import { Button, ButtonLink, Notice, PlainButton } from "@/components/kit";
import { Page } from "@/components/page";
import { DatasetPair, hrefOfDataset } from "@/components/pairs";
import { get } from "@/lib/api";
import { plural, usd } from "@/lib/format";
import { addressIn, isAbout, SILENT, together, withoutExample } from "@/lib/path";
import { useStudio } from "@/lib/studio-context";
import { useTalk } from "@/lib/talk";
import type { ChosenDatasets, DatasetLine, FoundDatasets } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const AT_ONCE = 4;
const WAITING = 3;
const COLUMNS_NAMED = 4;
const nameOf = (id: string) => (id.split("/").at(-1) ?? id).replace(/[-_]+/g, " ");
const publisherOf = (id: string) => (id.includes("/") ? id.split("/")[0]! : "Hugging Face");
export const hrefOfSearch = (text: string) => (addressIn(text) ? hrefOfDataset(addressIn(text)) : `/dataset/?${new URLSearchParams({ q: text })}`);

/** One real example of each dataset, a few read at once. They keep the order of the search. Another try reads only those that didn't answer. */
function useLines(ids: string[], language: string, tries: number) {
  const [lines, setLines] = useState<Record<string, DatasetLine>>({});
  const every = ids.join(" ");
  const read = useRef<{ search: string; lines: Record<string, DatasetLine> }>({ search: "", lines: {} });
  useEffect(() => {
    let current = true;
    const search = `${language} ${every}`;
    const answered = read.current.search === search ? Object.fromEntries(Object.entries(read.current.lines).filter(([, line]) => line.why !== SILENT)) : {};
    read.current = { search, lines: answered };
    const left = (every ? every.split(" ") : []).filter((id) => !(id in answered));
    setLines(answered);
    const next = async (): Promise<void> => {
      const dataset = left.shift();
      if (!current || dataset === undefined) return;
      const line = await get<DatasetLine>(`/datasets/line?${new URLSearchParams({ dataset, language })}`).catch(() => ({ dataset, why: "Can't be read", columns: [], line: null }));
      if (current) {
        read.current.lines = { ...read.current.lines, [dataset]: line };
        setLines(read.current.lines);
      }
      return next();
    };
    void Promise.all(Array.from({ length: AT_ONCE }, next));
    return () => { current = false; };
  }, [every, language, tries]);
  return lines;
}

/** The last line of every search, and the way on when nothing was found. Nothing is sent before the next page asks for it. */
function WriteOwn({ text, main }: { text: string; main: boolean }) {
  const { studio } = useStudio();
  const { model, cost } = useTalk();
  const most = studio?.writer === "claude" ? `, up to ${usd(cost + writingCost(studio, model, USUAL.examples) + writingCost(studio, model, USUAL.test))} with the test` : "";
  return (
    <div className="write-own">
      <div><h2>Write your own examples</h2><p className="quiet">Claude writes {USUAL.examples} from your sentence{most}. You read a few first.</p></div>
      <ButtonLink kind={main ? "main" : undefined} href={`/start/?${new URLSearchParams({ with: "claude", sentence: text })}`}>Write with Claude</ButtonLink>
    </div>
  );
}

function Finder({ text }: { text: string }) {
  const router = useRouter();
  const [typed, setTyped] = useState(text);
  return (
    <form className="finder" role="search" onSubmit={(event) => { event.preventDefault(); if (typed.trim()) router.push(hrefOfSearch(typed.trim())); }}>
      <div className="finder-line"><input name="text" autoComplete="off" maxLength={200} aria-label="Search for a dataset" value={typed} onChange={(event) => setTyped(event.target.value)} /><Button type="submit">Search</Button></div>
    </form>
  );
}

export function Results({ text }: { text: string }) {
  const { data, error, reload } = useLoaded<FoundDatasets>(`/datasets?${new URLSearchParams({ text })}`);
  const shelf = useLoaded<ChosenDatasets>("/datasets/chosen");
  const words = [...text.split(/\s+/), ...(data?.searched ?? [])];
  const checked = !data?.goal ? [] : (shelf.data?.datasets ?? []).filter((entry) => entry.goal.toLowerCase() === data.goal && entry.language === (data.language || "English") && isAbout(`${entry.name} ${entry.dataset}`, words));
  const ids = (data?.found ?? []).map((entry) => entry.id).filter((id) => !checked.some((entry) => entry.dataset === id));
  const [tries, setTries] = useState(0);
  const lines = useLines(ids, data?.language ?? "", tries);
  const read = ids.flatMap((id) => lines[id] ?? []);
  const reading = !data || read.length < ids.length;
  const cards = new Map((data?.found ?? []).map((entry) => [entry.id, entry]));
  const useful = read.flatMap(({ dataset, line }) => (line ? [{ ...line, dataset, name: nameOf(dataset), by: publisherOf(dataset), warned: cards.get(dataset)?.licence.care ?? false, downloads: cards.get(dataset)?.downloads ?? 0 }] : []));
  const shown = together([...checked.map((entry) => ({ ...entry, warned: false, downloads: Infinity })), ...useful]);
  const { toChoose, late, unread } = withoutExample(read);
  const total = shown.length;
  const none = !reading && total === 0;
  const silent = late.length > 0;
  const nothing = silent ? "Hugging Face asks to wait. Try again in a few minutes." : unread.length + toChoose.length > 0 ? "Nothing close to this can be used as it is." : "Hugging Face has nothing close to this.";
  const wider = data && [data.searched.length > 0 && `Also searched: ${data.searched.join(", ")}.`, data.language && `In ${data.language} first.`].filter(Boolean).join(" ");
  return (
    <div className="bringing">
      <Page title={text} back={TO_START} notices={error && <Notice tone="error" action={<Button onClick={() => void reload()}>Search again</Button>}>{error}</Notice>}>
        <div className="found">
          <Finder key={text} text={text} />
          {!error && <p className="found-line" role="status">{!data ? "Searching Hugging Face" : reading ? "Reading an example from each one" : none ? nothing : `${plural(total, "dataset")}, each with a real example.`} {!reading && wider && !(none && silent) && <span className="quiet">{wider}</span>}</p>}
          <ul className="pairs">
            {shown.map(({ first, copies }) => <DatasetPair key={first.dataset} entry={first} copies={copies} from={text} />)}
            {!error && reading && Array.from({ length: Math.min(WAITING, data ? ids.length - read.length : WAITING) }, (_, index) => <li key={index} className="pair waiting" aria-hidden><span className="vista flat" /><span><i /><i /></span><span><i /><i /></span></li>)}
          </ul>
          {!reading && toChoose.length > 0 && (
            <details className="unread" open={none}>
              <summary className="plain">{toChoose.length} {toChoose.length === 1 ? "needs" : "need"} you to choose {toChoose.length === 1 ? "its" : "their"} columns</summary>
              <ul>{toChoose.map(({ dataset, columns }) => <li key={dataset}><span><Link className="link" href={hrefOfDataset(dataset, "", text)}>{dataset}</Link></span><span className="quiet">{columns.slice(0, COLUMNS_NAMED).join(", ")}{columns.length > COLUMNS_NAMED && ` and ${columns.length - COLUMNS_NAMED} more`}</span></li>)}</ul>
            </details>
          )}
          {!reading && silent && <p className="late"><span>{late.length} not read yet</span><PlainButton onClick={() => setTries((before) => before + 1)}>Read again</PlainButton></p>}
          <WriteOwn text={text} main={none && toChoose.length === 0 && !silent} />
          {!reading && unread.length > 0 && (
            <details className="unread">
              <summary className="plain">{none && toChoose.length === 0 && !silent ? `${plural(unread.length, "dataset")} can't be used as ${unread.length === 1 ? "it is" : "they are"}` : `${unread.length} more can't be used as ${unread.length === 1 ? "it is" : "they are"}`}</summary>
              <ul>{unread.map(({ dataset, why }) => <li key={dataset}><span><Link className="link" href={hrefOfDataset(dataset, "", text)}>{dataset}</Link></span><span className="quiet">{why}</span></li>)}</ul>
            </details>
          )}
        </div>
      </Page>
    </div>
  );
}
