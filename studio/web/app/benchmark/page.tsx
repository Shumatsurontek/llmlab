"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { Results } from "@/components/benchmark";
import { Bar, ButtonLink, Empty, Loading, Notice, Picker, Tabs } from "@/components/kit";
import { Page } from "@/components/page";
import { ASIDE, Versions } from "@/components/versions";
import { useBenchmark, useStudio } from "@/lib/studio-context";

const VIEWS = [{ value: "setups", label: "Against prompts" }, { value: "versions", label: "Between versions" }];

function BenchmarkView() {
  const { studio } = useStudio();
  const router = useRouter();
  const query = useSearchParams();
  const project = studio?.projects[0]?.id;
  const { data, error } = useBenchmark();
  if (error && !data) return <Page title="Benchmark"><Notice tone="error">{error}</Notice></Page>;
  if (!data || !project) return <Page title="Benchmark"><Loading /></Page>;
  if (data.lines.length === 0) return <Page title="Benchmark"><Empty title="The first version measures everything" action={<ButtonLink kind="main" href="/training/">Go to training</ButtonLink>}>The original model and the best prompt are scored next to your first version.</Empty></Page>;
  const view = query.get("view") === "versions" ? "versions" : "setups";
  const tests = [...data.tests].sort((a, b) => Number(b.id === data.main_test) - Number(a.id === data.main_test)).map((entry) => ({ value: entry.id, label: `${entry.name}, ${entry.questions} messages` }));
  const sources = view === "versions" ? [...tests, { value: ASIDE, label: "Messages kept aside" }] : tests;
  const on = sources.find((source) => source.value === query.get("on"))?.value ?? data.main_test;
  const show = (nextView: string, nextOn: string) => router.replace(`/benchmark/?view=${nextView}&on=${nextOn}`);
  return (
    <Page
      title="Benchmark"
      actions={<Bar><Picker label="Messages the scores come from" value={on} onChange={(next) => show(view, next)} options={sources} /><ButtonLink kind="main" href="/new/">Train a new version</ButtonLink></Bar>}
      tabs={<Tabs label="What to compare" value={view} onChange={(next) => show(next, on)} options={VIEWS} />}
    >
      {view === "versions" ? <Versions key={on} project={project} on={on} /> : <Results key={on} data={data} test={on} />}
    </Page>
  );
}

export default function BenchmarkPage() {
  return <Suspense><BenchmarkView /></Suspense>;
}
