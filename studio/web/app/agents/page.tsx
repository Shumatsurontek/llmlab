"use client";

import { AgentsList } from "@/components/agents";
import { Loading, Notice } from "@/components/kit";
import { Page } from "@/components/page";
import type { AgentsPage } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

export default function Agents() {
  const { data, error, reload } = useLoaded<AgentsPage>("/agents");
  if (!data) return <Page title="Agents">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  return <AgentsList page={data} reload={reload} />;
}
