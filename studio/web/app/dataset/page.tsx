"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef, useState } from "react";
import { Begin, Chosen, ColumnPicks, costOf, End, Hits, HitsWait, Hub, LicenceLine, Lines, nextRows, type Picks, RowsSeen, SearchBox, takesOf, Verdict, Waits } from "@/components/datasets";
import { Answer, Button, Loading, Notice, Paragraph, TextButton } from "@/components/kit";
import { Page } from "@/components/page";
import { messageOf, post } from "@/lib/api";
import { count } from "@/lib/format";
import { hasManyLanguages, partToOpen } from "@/lib/path";
import { useStudio } from "@/lib/studio-context";
import type { AboutDataset, ColumnsChosen, DatasetLook, FoundDatasets, TraceReport } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const TITLE = "Hugging Face";
const IDEAS: [string, string][] = [["Customer support", "customer support"], ["School maths", "gsm8k"], ["Science questions", "ai2_arc"], ["Common sense", "commonsense_qa"]];
const AMOUNTS = [500, 1_000, 2_000, 4_000];
const numbers = (values: number[]) => values.map((value) => `${count(value)}`);

type Place = { config: string; split: string };

/** Read again after each choice. The last answer stays on screen, marked as old, until the next one. */
function useLook(dataset: string, place: Place, chosen: ColumnsChosen | null, rows: number) {
  const [look, setLook] = useState<DatasetLook | null>(null);
  const [error, setError] = useState("");
  const [behind, setBehind] = useState(true);
  const [tries, setTries] = useState(0);
  const asked = useRef(0);
  useEffect(() => {
    const own = ++asked.current;
    setError("");
    setBehind(true);
    post<DatasetLook>("/datasets/look", { dataset, ...place, chosen, rows })
      .then((found) => own === asked.current && setLook(found))
      .catch((problem) => { if (own === asked.current) setError(messageOf(problem)); })
      .finally(() => { if (own === asked.current) setBehind(false); });
  }, [dataset, place, chosen, rows, tries]);
  return { look, error, behind, again: () => setTries((before) => before + 1) };
}

/** Parts in several languages wait for a choice. Any other dataset opens on its first part. */
function Readable({ about }: { about: AboutDataset }) {
  const { parts, licence } = about;
  const [config, setConfig] = useState(partToOpen(parts, about.languages));
  const part: Picks[] = parts.length === 1 ? [] : [{ label: "Part", value: config, options: [...(config ? [] : [""]), ...parts.map((entry) => entry.name)], labels: [...(config ? [] : ["Choose"]), ...parts.map((entry) => entry.label)], onChange: setConfig }];
  if (config) return <OnePart key={config} about={about} config={config} part={part} />;
  return (
    <>
      <Verdict title={`Which of its ${count(parts.length)} parts?`} id={about.id} link={about.link} />
      <ColumnPicks look={null} places={part} onChange={() => {}} />
      <Paragraph>It holds {about.languages}. Choose the part in your language.</Paragraph>
      <Lines items={[{ name: "Licence", care: licence.care, text: <LicenceLine licence={licence} /> }]} />
      <End note="Choose a part first."><Button kind="main" disabled>Import</Button></End>
    </>
  );
}

function OnePart({ about, config, part }: { about: AboutDataset; config: string; part: Picks[] }) {
  const router = useRouter();
  const { splits, label } = about.parts.find((entry) => entry.name === config)!;
  const named = about.parts.length > 1 ? `Part: ${label}. ` : "";
  const [place, setPlace] = useState<Place>(() => ({ config, split: (splits.find((split) => split.name === "train") ?? splits[0]!).name }));
  const [chosen, setChosen] = useState<ColumnsChosen | null>(null);
  const [wanted, setWanted] = useState(AMOUNTS.at(-1)!);
  const [from, setFrom] = useState(0);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState("");
  const available = splits.find((split) => split.name === place.split)!.rows;
  const amounts = [...new Set([...AMOUNTS.filter((amount) => amount < available), Math.min(available, about.most_rows)])];
  const amount = Math.min(wanted, amounts.at(-1)!);
  const { look, error, behind, again } = useLook(about.id, place, chosen, amount);
  const move = (next: Place) => { setPlace(next); setChosen(null); };
  const { licence } = about;
  const none = licence.name === "";
  const mixed = about.parts.length === 1 && hasManyLanguages(about.languages);
  const bring = async () => {
    setBusy(true);
    setFailed("");
    try {
      const { id } = await post<TraceReport>("/datasets/import", { dataset: about.id, ...place, chosen: look!.chosen, rows: amount });
      router.push(`/traces/?import=${id}&part=create`);
    } catch (problem) {
      setFailed(messageOf(problem));
      setBusy(false);
    }
  };
  const places = [
    ...part,
    ...(splits.length > 1 ? [{ label: "From", value: place.split, options: splits.map((split) => split.name), onChange: (split: string) => move({ ...place, split }) }] : []),
    ...(amounts.length > 1 ? [{ label: "Rows", value: String(amount), options: amounts.map(String), labels: numbers(amounts), onChange: (value: string) => setWanted(Number(value)) }] : []),
  ];
  return (
    <>
      <Verdict title={look ? look.title : error ? "Its rows can't be read" : "Reading its rows"} id={about.id} link={about.link} />
      <ColumnPicks look={look} places={places} onChange={setChosen}>
        {look && look.rows.length > 6 && <TextButton onClick={() => setFrom(nextRows)}>Other rows</TextButton>}
      </ColumnPicks>
      {(error || failed) && <Notice tone="error" action={error && <Button onClick={again}>Try again</Button>}>{error || failed}</Notice>}
      {look ? (
        <>
          <RowsSeen look={look} from={from} />
          <Lines items={[
            ...(look.stop ? [] : [{ name: "Score", text: look.score }, { name: "Takes", text: takesOf(look, available) }]),
            ...(mixed ? [{ name: "Languages", care: true, text: `${about.languages}, mixed together. The model learns all of them.` }] : []),
            { name: "Licence", care: licence.care, text: <LicenceLine licence={licence} /> },
          ]} />
          <End note={busy ? "Reading and checking each row." : behind ? "Reading its rows." : look.stop || `${named}${costOf(look)}`}>
            <Button kind={none ? undefined : "main"} disabled={busy || behind || error !== "" || look.stop !== ""} onClick={() => void bring()}>{busy ? "Importing…" : none ? "Import anyway" : `Import ${count(look.takes || amount)} rows`}</Button>
          </End>
        </>
      ) : !error && <Waits>Hugging Face sends them to this Mac. It can take a few seconds.</Waits>}
    </>
  );
}

function One({ id }: { id: string }) {
  const { data, error, reload } = useLoaded<AboutDataset>(`/datasets/about?dataset=${encodeURIComponent(id)}`);
  if (error) return <Notice tone="error" action={<Button onClick={() => void reload()}>Try again</Button>}>{error}</Notice>;
  if (!data) return <Waits>Opening {id}</Waits>;
  if (!data.problem && data.parts.length > 0) return <Readable about={data} />;
  return (
    <>
      <Verdict title={data.gated ? "This dataset asks you to accept its terms" : "The studio can't read this one"} id={data.id} link={data.link} />
      <Paragraph>{data.problem || "Hugging Face has no rows to show for it."}</Paragraph>
      {(!data.gated || data.licence.name) && <Lines items={[{ name: "Licence", care: data.licence.care, text: <LicenceLine licence={data.licence} /> }]} />}
    </>
  );
}

function Results({ text, id, search, pick }: { text: string; id: string | null; search: (text: string) => void; pick: (id: string) => void }) {
  const { data, error, reload } = useLoaded<FoundDatasets>(`/datasets?text=${encodeURIComponent(text)}`);
  const head = <SearchBox key={text} value={text} onSearch={search} />;
  if (error) return <Page title={TITLE} actions={head}><Answer title={error} action={<Button kind="main" onClick={() => void reload()}>Search again</Button>}>The rest of the studio works without Hugging Face.</Answer></Page>;
  if (!data) return <Page title={TITLE} actions={head}><Hub><HitsWait /><Chosen><Waits>Searching Hugging Face</Waits></Chosen></Hub></Page>;
  if (data.found.length === 0) return <Page title={TITLE} actions={head}><Answer title={`No dataset for “${text}”`}>Check the spelling, or try fewer words. You can also paste a dataset&apos;s address.</Answer></Page>;
  const chosen = data.found.find((entry) => entry.id === id)?.id ?? data.found[0]!.id;
  const hidden = data.hidden === 0 ? "" : data.hidden === 1 ? " One without text is hidden." : ` ${data.hidden} without text are hidden.`;
  const wider = [data.searched.length > 0 && `Also searched: ${data.searched.join(", ")}.`, data.language && `In ${data.language} first.`].filter(Boolean).join(" ");
  return (
    <Page title={TITLE} actions={head}>
      <Hub>
        <Hits found={data.found} chosen={chosen} onPick={pick} note={data.by_address ? "Found by its address." : `${wider || "The most downloaded first."}${hidden}`} />
        <Chosen><One key={chosen} id={chosen} /></Chosen>
      </Hub>
    </Page>
  );
}

function FromQuery() {
  const query = useSearchParams();
  const router = useRouter();
  const { studio, error } = useStudio();
  const id = query.get("id");
  const text = query.get("q") ?? id ?? "";
  const search = (wanted: string) => router.push(`/dataset/?${new URLSearchParams({ q: wanted })}`);
  const pick = (chosen: string) => router.replace(`/dataset/?${new URLSearchParams({ q: text, id: chosen })}`, { scroll: false });
  if (!studio) return <Page title={TITLE}>{!error && <Loading />}</Page>;
  if (!text) return <><Page title={TITLE} /><Begin words={query.get("words") ?? ""} ideas={IDEAS} onSearch={search} /></>;
  return <Results key={text} text={text} id={id} search={search} pick={pick} />;
}

export default function DatasetPage() {
  return <Suspense><FromQuery /></Suspense>;
}
