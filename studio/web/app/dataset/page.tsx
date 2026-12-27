"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { OneDataset, TO_START } from "@/components/bringing";
import { Loading } from "@/components/kit";
import { FileColumns } from "@/components/file-columns";
import { Own } from "@/components/own";
import { Messages, Page } from "@/components/page";
import { Results } from "@/components/results";
import { Starts } from "@/components/starts";
import { useStudio } from "@/lib/studio-context";

/** A dataset, a file, the columns of one, the results of a search, or the ways to start: the address says which. */
function FromQuery() {
  const query = useSearchParams();
  const { studio, error } = useStudio();
  const [id, text, file, part, columns] = ["id", "q", "file", "part", "columns"].map((name) => query.get(name) ?? "") as [string, string, string, string, string];
  if (!studio) return <Page title="New use case">{!error && <Loading />}</Page>;
  if (columns) return <FileColumns key={columns} name={columns} />;
  if (file) return <Own key={file} id={file} />;
  if (id) return <OneDataset key={`${id} ${part}`} id={id} part={part} back={text ? { href: `/dataset/?${new URLSearchParams({ q: text })}`, label: "Results" } : TO_START} />;
  if (text) return <Results key={text} text={text} />;
  return <><Messages /><Starts words={query.get("words") ?? ""} /></>;
}

export default function DatasetPage() {
  return <Suspense><FromQuery /></Suspense>;
}
