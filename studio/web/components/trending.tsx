"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { hrefOfDataset, nameOf, publisherOf } from "@/components/pairs";
import { get, messageOf, post } from "@/lib/api";
import { isOld, rowsOf, since } from "@/lib/format";
import type { TrendingDatasets } from "@/lib/types";

const PATH = "/datasets/trending";
const WAITING = 4;
type Entry = TrendingDatasets["datasets"][number];

const Named = ({ id }: { id: string }) => <Link href={hrefOfDataset(id)} data-tip={id}>{nameOf(id)}<span>, by {publisherOf(id)}</span></Link>;
const Row = ({ entry }: { entry: Entry }) => (
  <li className="trend">
    <Named id={entry.id} />
    <span>{entry.learns || entry.why}</span>
    <span className="num">{entry.rows > 0 && rowsOf(entry.rows)}</span>
  </li>
);

/** What is popular on Hugging Face now, those the studio can train on first. The last list shows at once, and an old one is read again behind it. */
export function Trending() {
  const [list, setList] = useState<TrendingDatasets | null>(null);
  const [reading, setReading] = useState(true);
  const [problem, setProblem] = useState("");
  const read = () => {
    setReading(true);
    return post<TrendingDatasets>(PATH).then((told) => { setList(told); setProblem(told.problem); }).catch((error) => setProblem(messageOf(error))).finally(() => setReading(false));
  };
  useEffect(() => {
    get<TrendingDatasets>(PATH)
      .then((held) => { setList(held); if (held.old) return read(); setReading(false); })
      .catch((error) => { setProblem(messageOf(error)); setReading(false); });
  }, []);
  const entries = list?.datasets ?? [];
  const [can, others] = [entries.filter((entry) => !entry.why), entries.filter((entry) => entry.why)];
  const known = Boolean(list?.read_at);
  const age = known && isOld(list!.read_at) ? `Read ${since(list!.read_at)}.` : "";
  const never = !reading && !known;
  return (
    <section className="trending" aria-labelledby="trending" aria-busy={reading}>
      <div className="trending-head">
        <h2 id="trending">Trending</h2>
        <p className="quiet" role="status">{problem && !reading ? problem : "Popular on Hugging Face, not checked."} {age}{problem && !reading && <> <button type="button" className="link" onClick={() => void read()}>Try again</button></>}</p>
      </div>
      {never ? <p className="quiet none-here">The list shows once Hugging Face answers.</p> : (
        <ul>
          {can.map((entry) => <Row key={entry.id} entry={entry} />)}
          {!known && Array.from({ length: WAITING }, (_, index) => <li key={index} className="trend" aria-hidden />)}
        </ul>
      )}
      {others.length > 0 && (
        <details>
          <summary className="plain">{others.length} more can&apos;t be used as {others.length === 1 ? "it is" : "they are"}</summary>
          <ul>{others.map((entry) => <Row key={entry.id} entry={entry} />)}</ul>
        </details>
      )}
    </section>
  );
}
