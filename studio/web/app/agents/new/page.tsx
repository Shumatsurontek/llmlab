"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect } from "react";

/** The old address of the start of a conversation. The list, the start and the conversation are one page now. */
function Moved() {
  const [router, query] = [useRouter(), useSearchParams().toString()];
  useEffect(() => router.replace(query ? `/agents/?${query}` : "/agents/"), [router, query]);
  return null;
}

export default function OldAddress() {
  return <Suspense><Moved /></Suspense>;
}
