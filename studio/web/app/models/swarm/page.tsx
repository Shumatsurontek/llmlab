"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect } from "react";

/** The old address of the swarms. What was saved there is read among the conversations. */
function Moved() {
  const [router, id] = [useRouter(), useSearchParams().get("id")];
  useEffect(() => router.replace(id ? `/agents/talk/?swarm=${encodeURIComponent(id)}` : "/agents/"), [router, id]);
  return null;
}

export default function SwarmPage() {
  return <Suspense><Moved /></Suspense>;
}
