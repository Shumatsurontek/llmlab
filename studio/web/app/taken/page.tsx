"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { Loading } from "@/components/kit";
import { TakenPage } from "@/components/own";
import { Page } from "@/components/page";
import { Starts } from "@/components/starts";
import { useStudio } from "@/lib/studio-context";

function FromQuery() {
  const query = useSearchParams();
  const { studio, error } = useStudio();
  const id = query.get("import");
  if (!studio) return <Page title="New use case">{!error && <Loading />}</Page>;
  return id ? <TakenPage key={id} id={id} even={query.get("even") === "1"} /> : <Starts />;
}

export default function TakenRoute() {
  return <Suspense><FromQuery /></Suspense>;
}
