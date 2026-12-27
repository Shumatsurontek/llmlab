"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect } from "react";
import { LiveTalk, OldTalk } from "@/components/talk-live";

function FromQuery() {
  const query = useSearchParams();
  const router = useRouter();
  const [id, swarm] = [query.get("id"), query.get("swarm")];
  const nothing = !id && !swarm;
  useEffect(() => { if (nothing) router.replace("/agents/"); }, [nothing, router]);
  if (id) return <LiveTalk key={id} id={id} />;
  return swarm ? <OldTalk key={swarm} id={swarm} /> : null;
}

export default function Talk() {
  return <Suspense><FromQuery /></Suspense>;
}
