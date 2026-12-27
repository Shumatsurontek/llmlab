"use client";

import { Loading, Notice } from "@/components/kit";
import { StartTalk } from "@/components/talk-start";
import type { AgentsPage } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

export default function NewTalk() {
  const { data, error } = useLoaded<AgentsPage>("/agents");
  if (!data) return <div className="agents gather"><div className="head"><h1>Start a conversation</h1></div>{error ? <Notice tone="error">{error}</Notice> : <Loading />}</div>;
  return <StartTalk page={data} />;
}
