"use client";

import { useSearchParams } from "next/navigation";
import { Suspense, useEffect } from "react";
import { ButtonLink, Empty, Loading, Notice } from "@/components/kit";
import { ModelPlaces } from "@/components/model-places";
import { Page } from "@/components/page";
import { SwarmResult } from "@/components/swarm-result";
import { StartSwarm } from "@/components/swarm-start";
import { useStudio } from "@/lib/studio-context";
import type { Swarm, SwarmStart } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const FEWEST = 2;

function One({ id }: { id: string }) {
  const { project, choose } = useStudio();
  const { data, error, reload } = useLoaded<Swarm>(`/swarms/${id}`);
  const own = data?.project;
  useEffect(() => { if (own && project && own !== project.id) choose(own); }, [own, project, choose]);
  if (!data) return <Page title="Models" tabs={<ModelPlaces open="swarm" />}>{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  return <SwarmResult key={id} swarm={data} reload={reload} />;
}

function Start({ version }: { version?: number }) {
  const project = useStudio().project?.id;
  const { data, error } = useLoaded<SwarmStart>(project ? `/projects/${project}/swarms` : "");
  if (!project || !data) return <Page title="Models" tabs={<ModelPlaces open="swarm" version={version} />}>{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  if (data.models.length < FEWEST) return <Page title="Models" tabs={<ModelPlaces open="swarm" version={version} />}><Empty title="It takes two models to talk" action={<ButtonLink kind="main" href="/training/">Go to training</ButtonLink>}>Each version you train can speak here, next to the original model.</Empty></Page>;
  return <StartSwarm key={project} project={project} version={version} start={data} />;
}

function FromQuery() {
  const query = useSearchParams();
  const id = query.get("id");
  return id ? <One id={id} /> : <Start version={Number(query.get("version")) || undefined} />;
}

export default function SwarmPage() {
  return <Suspense><FromQuery /></Suspense>;
}
