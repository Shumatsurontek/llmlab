"use client";

import { useEffect, useRef, useState } from "react";
import { PlainButton } from "@/components/kit";
import { messageOf, post } from "@/lib/api";
import { useStudio } from "@/lib/studio-context";
import type { TraceReport } from "@/lib/types";

const MOST_NAME = 60;
const SAVE_DELAY_MS = 400;
const same = (one: string, other: string) => one.trim().toLowerCase() === other.trim().toLowerCase();

/** The suggested name, with the first number that makes it a new one: a dataset can be taken again. */
function unused(name: string, names: string[]) {
  const tries = [name, ...names.map((_, place) => `${name} ${place + 2}`)];
  return name && (tries.find((one) => !names.some((other) => same(other, one))) ?? name);
}

/** The name of the use case, kept with the import as soon as it is written. A refused name is not saved. */
export function useNaming(report: TraceReport, asked: string | null) {
  const { studio } = useStudio();
  const [written, setName] = useState(asked ?? (report.name || null));
  const name = written ?? unused(report.suggested_name.name, studio?.projects.map((project) => project.name) ?? []);
  const [failed, setFailed] = useState("");
  const saved = useRef(report.name);
  const taken = report.project ? undefined : studio?.projects.find((project) => same(project.name, name));
  const refused = taken ? `There is already a use case named ${taken.name}. Choose another name.` : failed;
  useEffect(() => {
    setFailed("");
    if (taken || report.project || name.trim() === saved.current) return;
    let current = true;
    const timer = window.setTimeout(() => {
      post<{ name: string }>(`/traces/${report.id}/name`, { name })
        .then((kept) => { saved.current = kept.name; })
        .catch((problem) => { if (current) setFailed(messageOf(problem)); });
    }, SAVE_DELAY_MS);
    return () => { current = false; window.clearTimeout(timer); };
  }, [name, taken, report.id, report.project]);
  return { name, setName, refused, suggested: report.suggested_name };
}

export function Naming({ naming: { name, setName, refused, suggested } }: { naming: ReturnType<typeof useNaming> }) {
  const field = useRef<HTMLInputElement>(null);
  const take = () => { setName(suggested.name); field.current?.focus(); };
  return (
    <div className="naming">
      <label htmlFor="import-name">Use case name</label>
      <input ref={field} id="import-name" className="field" maxLength={MOST_NAME} autoComplete="off" placeholder="Order questions" aria-describedby="import-name-note" aria-invalid={refused !== ""} value={name} onChange={(event) => setName(event.target.value)} />
      <p id="import-name-note" className={refused ? "refusal" : undefined} role="status">
        {refused || (name.trim() ? (name === suggested.name ? suggested.from : "You can change it until you create the use case.") : suggested.name ? <PlainButton onClick={take}>Use “{suggested.name}”</PlainButton> : "You can also name it at the end.")}
      </p>
    </div>
  );
}
