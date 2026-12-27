import { useCallback, useState } from "react";
import { ApiError, messageOf, post } from "./api";
import type { TraceReport } from "./types";

export type Failure = { error: string; whole: number; retry: () => void };
export type Dropped = { name: string; bytes: number };

/** Reads files one after the other into one import. A file that stops in the middle asks before its whole lines are used. */
export function useReading(into: string | undefined, done: (report: TraceReport) => void | Promise<void>) {
  const [now, setNow] = useState("");
  const [files, setFiles] = useState<Dropped[]>([]);
  const [failure, setFailure] = useState<Failure | null>(null);
  const read = useCallback(async (given: File[], target: string | undefined, wholeOnly: boolean) => {
    setFailure(null);
    let known = target;
    let report: TraceReport | null = null;
    let failed = false;
    for (const [index, file] of given.entries()) {
      setNow(file.name);
      const query = new URLSearchParams({ name: file.name, whole_lines_only: String(wholeOnly && index === 0), ...(known && { into: known }) });
      try {
        report = await post<TraceReport>(`/traces/files?${query}`, file);
        known = report.id;
      } catch (problem) {
        const so = known;
        failed = true;
        setFailure({ error: messageOf(problem), whole: problem instanceof ApiError ? problem.whole ?? 0 : 0, retry: () => void read(given.slice(index), so, true) });
        break;
      }
    }
    try {
      if (report) await done(report);
      if (!failed) setFiles([]);
    } catch (problem) {
      setFailure({ error: messageOf(problem), whole: 0, retry: () => {} });
    }
    setNow("");
  }, [done]);
  const add = useCallback((given: File[]) => {
    setFiles(given.map((file) => ({ name: file.name, bytes: file.size })));
    void read(given, into, false);
  }, [into, read]);
  const forget = useCallback(() => { setFailure(null); setFiles([]); }, []);
  return { add, now, files, failure, forget };
}
