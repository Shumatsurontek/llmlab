import { useRouter } from "next/navigation";
import { useCallback, useState } from "react";
import { ApiError, messageOf, post } from "./api";
import type { ColumnsChosen, TraceReport } from "./types";
import { askedOf, holdFile } from "./unsure-file";

export type Failure = { error: string; whole: number; retry: () => void };
export type Dropped = { name: string; bytes: number };

/** Reads files one after the other into one import. A file that stops in the middle asks before its whole lines are used,
 * and one whose columns are unsure opens the page where they are chosen. */
export function useReading(into: string | undefined, done: (report: TraceReport) => void | Promise<void>) {
  const router = useRouter();
  const [now, setNow] = useState("");
  const [files, setFiles] = useState<Dropped[]>([]);
  const [failure, setFailure] = useState<Failure | null>(null);
  const read = useCallback(async (given: File[], target: string | undefined, wholeOnly: boolean, chosen: ColumnsChosen | null) => {
    setFailure(null);
    let known = target;
    let report: TraceReport | null = null;
    let failed = false;
    for (const [index, file] of given.entries()) {
      setNow(file.name);
      const query = new URLSearchParams({ ...askedOf(file.name, wholeOnly && index === 0, index === 0 ? chosen : null), ...(known && { into: known }) });
      try {
        report = await post<TraceReport>(`/traces/files?${query}`, file);
        known = report.id;
      } catch (problem) {
        const so = known;
        failed = true;
        if (problem instanceof ApiError && problem.columns) {
          setNow("");
          setFiles([]);
          router.push(holdFile({ file, rest: given.slice(index + 1), into: so, wholeOnly: wholeOnly && index === 0 }));
          return;
        }
        setFailure({ error: messageOf(problem), whole: problem instanceof ApiError ? problem.whole ?? 0 : 0, retry: () => void read(given.slice(index), so, true, index === 0 ? chosen : null) });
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
  }, [done, router]);
  const add = useCallback((given: File[], chosen: ColumnsChosen | null = null, wholeOnly = false) => {
    setFiles(given.map((file) => ({ name: file.name, bytes: file.size })));
    void read(given, into, wholeOnly, chosen);
  }, [into, read]);
  const forget = useCallback(() => { setFailure(null); setFiles([]); }, []);
  return { add, now, files, failure, forget };
}
