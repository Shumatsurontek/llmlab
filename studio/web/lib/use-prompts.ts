"use client";

import { useEffect, useState } from "react";
import { messageOf, post } from "@/lib/api";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { PromptCheck } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const FOLLOW_MS = 2_000;

/** The measure of the original and its prompts, followed while it runs. `scored` once the test has scored them, which counts more. */
export function usePrompts(project: string, model: string) {
  const { off } = useStudio();
  const benchmark = useBenchmark().data;
  const { data: check, error, reload } = useLoaded<PromptCheck>(`/projects/${project}/prompts?model=${encodeURIComponent(model)}`);
  const [failed, setFailed] = useState("");
  const busy = check?.status === "waiting" || check?.status === "running";
  useEffect(() => {
    if (!busy || off) return;
    const timer = window.setInterval(() => void reload(), FOLLOW_MS);
    return () => window.clearInterval(timer);
  }, [busy, off, reload]);
  const act = async (address: string) => {
    setFailed("");
    try {
      await post(`/projects/${project}/prompts${address}`, { model });
    } catch (problem) {
      setFailed(messageOf(problem));
    }
    await reload();
  };
  const scored = benchmark?.lines.some((line) => line.model === model && line.kind !== "trained" && line.tests[benchmark.main_test]) ?? false;
  return { benchmark, check, error, failed, busy, scored, act, reload };
}
