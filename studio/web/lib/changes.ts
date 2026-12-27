"use client";

import { useCallback, useEffect, useState } from "react";
import { get, messageOf, post } from "./api";
import { useStudio } from "./studio-context";
import type { Change, NextSet } from "./types";
import { useLoaded } from "./use-loaded";

const FOLLOW_MS = 1_000;

/** The next set, and the change being prepared in it. Reading continues when the page is closed. */
export function useChanges(project: string) {
  const { off, reload: refresh } = useStudio();
  const path = `/projects/${project}`;
  const { data, error: unread, reload } = useLoaded<NextSet>(`${path}/next-set`);
  const [now, setNow] = useState<Change | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (data) setNow(data.now); }, [data]);
  const reading = now?.state === "reading";
  const id = now?.id;
  useEffect(() => {
    if (!reading || !id || off) return;
    const timer = window.setInterval(() => void get<Change>(`${path}/changes/${id}`).then(setNow).catch((problem) => setError(messageOf(problem))), FOLLOW_MS);
    return () => { window.clearInterval(timer); void refresh(); };
  }, [reading, id, off, path, refresh]);
  const act = useCallback(async (address: string, body: unknown = {}) => {
    setBusy(true);
    setError("");
    try {
      const found = await post<Change>(`${path}/changes${address}`, body);
      if (address === "" || address.endsWith("/stop")) setNow(found.state === "dropped" ? null : found);
      else { await reload(); await refresh(); }
      return true;
    } catch (problem) {
      setError(messageOf(problem));
      return false;
    } finally {
      setBusy(false);
    }
  }, [path, reload, refresh]);
  return { data, now, reading, error: error || unread, busy, act };
}
export type Changing = ReturnType<typeof useChanges>;
