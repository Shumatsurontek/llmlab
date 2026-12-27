"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { Goals } from "@/components/goals";
import { Loading, Picker } from "@/components/kit";
import { Page } from "@/components/page";
import { useStudio } from "@/lib/studio-context";

const TO_START = { href: "/start/", label: "New use case" };

function GoalsView() {
  const { studio } = useStudio();
  const router = useRouter();
  const query = useSearchParams();
  if (!studio) return <Page title="Goals" back={TO_START}><Loading /></Page>;
  const model = studio.models.find((entry) => entry.id === (query.get("model") ?? studio.pipelines[0]?.model))?.id ?? studio.default_model;
  return (
    <div className="bringing"><Page title="Goals" back={TO_START} actions={<Picker label="Model" value={model} onChange={(next) => router.replace(`/goals/?model=${encodeURIComponent(next)}`)} options={studio.models.map((entry) => ({ value: entry.id, label: entry.name }))} />}>
      <Goals key={model} model={model} />
    </Page></div>
  );
}

export default function GoalsPage() {
  return <Suspense><GoalsView /></Suspense>;
}
