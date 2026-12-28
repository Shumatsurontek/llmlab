"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { Results } from "@/components/benchmark";
import { ButtonLink, Empty, Loading, Notice, Tabs } from "@/components/kit";
import { Page } from "@/components/page";
import { ASIDE, Versions } from "@/components/versions";
import { useBenchmark, useStudio } from "@/lib/studio-context";

const VIEWS = [{ value: "setups", label: "Against prompts" }, { value: "versions", label: "Between versions" }];

function BenchmarkView() {
  const project = useStudio().project?.id;
  const router = useRouter();
  const query = useSearchParams();
  const { data, error, reload } = useBenchmark();
  if (error && !data) return <Page title="Benchmark"><Notice tone="error">{error}</Notice></Page>;
  if (!data || !project) return <Page title="Benchmark"><Loading /></Page>;
  if (data.lines.length === 0) return <Page title="Benchmark"><Empty title="The first version measures everything" action={<ButtonLink kind="main" href="/training/">Go to training</ButtonLink>}>The plain prompt is scored with your first version, then the other prompts, one by one.</Empty></Page>;
  const view = VIEWS.find((one) => one.value === query.get("view"))?.value ?? (data.game ? "versions" : "setups");
  const asked = query.get("on");
  const tests = [data.main_test, ...data.tests.map((entry) => entry.id)];
  const sources = view === "versions" ? [...(data.game ? [data.game.id] : []), ...tests, ASIDE] : tests;
  const on = sources.find((source) => source === asked) ?? sources[0]!;
  return (
    <Page
      title="Benchmark"
      actions={<ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>}
      tabs={<Tabs label="What to compare" value={view} onChange={(next) => router.replace(`/benchmark/?view=${next}${on === asked ? `&on=${on}` : ""}`)} options={VIEWS} />}
    >
      {view === "versions" ? <Versions key={on} project={project} on={on} /> : <Results key={on} data={data} project={project} test={on} onScored={reload} />}
    </Page>
  );
}

export default function BenchmarkPage() {
  return <Suspense><BenchmarkView /></Suspense>;
}
