"use client";

import { useCallback, useEffect, useState } from "react";
import { get, messageOf } from "./api";
import { useStudio } from "./studio-context";

export type Loaded<T> = { data: T | null; error: string; reload: () => Promise<void> };

/** One answer of the studio, asked again when the path changes. An empty path asks for nothing. */
export function useLoaded<T>(path: string): Loaded<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState("");
  const reload = useCallback(async () => {
    if (!path) return;
    try {
      setData(await get<T>(path));
      setError("");
    } catch (problem) {
      setError(messageOf(problem));
    }
  }, [path]);
  useEffect(() => {
    let current = true;
    setData(null);
    setError("");
    if (path) get<T>(path).then((found) => current && setData(found)).catch((problem) => current && setError(messageOf(problem)));
    return () => { current = false; };
  }, [path]);
  const { off } = useStudio();
  useEffect(() => {
    if (!off && data === null) void reload();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [off]);
  return { data, error, reload };
}
