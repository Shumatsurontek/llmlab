"use client";

import { useCallback, useEffect, useState } from "react";
import { messageOf, post } from "./api";
import { useStudio } from "./studio-context";
import type { JudgeDesk } from "./types";
import { useLoaded } from "./use-loaded";

const FOLLOW_MS = 1_000;

/** The judge of a use case and the check in progress. Its reading goes on when the page is closed. */
export function useJudge(project: string) {
  const { off, reload: refresh } = useStudio();
  const path = `/projects/${project}/judge`;
  const { data, error: unread, reload } = useLoaded<JudgeDesk>(path);
  const [desk, setDesk] = useState<JudgeDesk | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (data) setDesk(data); }, [data]);
  const working = desk?.stage === "reading" || desk?.stage === "scoring";
  useEffect(() => {
    if (!working || off) return;
    const timer = window.setInterval(() => void reload(), FOLLOW_MS);
    return () => { window.clearInterval(timer); void refresh(); };
  }, [working, off, reload, refresh]);
  const act = useCallback(async (action: string, body: unknown = {}) => {
    setBusy(true);
    setError("");
    try {
      const found = await post<JudgeDesk>(`${path}/${action}`, body);
      setDesk(found);
      if (action === "use" || action === "rules" || found.stage === "result") void refresh();
      return true;
    } catch (problem) {
      setError(messageOf(problem));
      return false;
    } finally {
      setBusy(false);
    }
  }, [path, refresh]);
  return { desk, working, busy, error: error || unread, act };
}
export type Judging = ReturnType<typeof useJudge>;
