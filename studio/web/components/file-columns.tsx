"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Closed, TO_START } from "@/components/bringing";
import { Columns } from "@/components/columns";
import { Button, Notice } from "@/components/kit";
import { Page } from "@/components/page";
import { hrefOfOwn } from "@/components/pairs";
import { AddFiles, useFiles } from "@/components/traces";
import { messageOf, post } from "@/lib/api";
import type { ColumnsChosen, DatasetSummary, TraceReport } from "@/lib/types";
import { askedOf, heldFile, type UnsureFile } from "@/lib/unsure-file";

const wrap = (name: string, children: React.ReactNode, actions?: React.ReactNode, notices?: React.ReactNode) => <div className="bringing"><Page title={name} back={TO_START} actions={actions} notices={notices}>{children}</Page></div>;

function Choosing({ held }: { held: UnsureFile }) {
  const router = useRouter();
  const { file, rest, into, wholeOnly } = held;
  const [chosen, setChosen] = useState<ColumnsChosen | null>(null);
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const files = useFiles(into, (report: TraceReport) => router.push(hrefOfOwn(report.id)));
  useEffect(() => {
    let current = true;
    setBusy(true);
    setError("");
    post<DatasetSummary>(`/traces/files/columns?${new URLSearchParams(askedOf(file.name, wholeOnly, chosen))}`, file)
      .then((found) => current && setSummary(found))
      .catch((problem) => current && setError(messageOf(problem)))
      .finally(() => current && setBusy(false));
    return () => { current = false; };
  }, [file, wholeOnly, chosen]);
  const notices = <>{files.message}{error && <Notice tone="error">{error}</Notice>}</>;
  if (!summary) return wrap(file.name, !error && <Closed from={file.name} title="Reading it" band />, undefined, notices);
  const answer = summary.answers[0];
  const ready = !busy && !files.reading && !error && answer !== undefined && summary.stop === "" && answer.stop === "";
  return wrap(
    file.name,
    <Columns from={file.name} summary={summary} busy={busy} onChange={setChosen} />,
    <Button kind="main" disabled={!ready} onClick={() => files.add([file, ...rest], summary.chosen, wholeOnly)}>Look at the examples</Button>,
    notices,
  );
}

/** Which columns of a dropped file the model reads, when their names don't say it. */
export function FileColumns({ name }: { name: string }) {
  const router = useRouter();
  const [held] = useState(heldFile);
  const files = useFiles(undefined, (report) => router.push(hrefOfOwn(report.id)));
  if (held?.file.name === name) return <Choosing held={held} />;
  return wrap(name, <Closed from={name} title="Drop the file again" line="This page was reloaded, and the file is only kept once you take it." />, <AddFiles look="main" busy={files.reading} onFiles={files.add}>Choose the file</AddFiles>, files.message);
}
