"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { AgentsPlace } from "@/components/agents";
import { OldTalk } from "@/components/talk-live";

function FromQuery() {
  const query = useSearchParams();
  const swarm = query.get("swarm");
  return swarm ? <OldTalk key={swarm} id={swarm} /> : <AgentsPlace id={query.get("id")} />;
}

export default function AgentsAddress() {
  return <Suspense><FromQuery /></Suspense>;
}
