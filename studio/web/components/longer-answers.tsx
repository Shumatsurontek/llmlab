"use client";

import { useEffect, useRef, useState } from "react";
import { Button, Notice } from "@/components/kit";
import { messageOf, post } from "@/lib/api";
import { minutes } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Longer } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";
import { longerSaid } from "@/lib/worth";

const FOLLOW_MS = 4_000;

/** Asks the cut answers again with more room, on a click. The table keeps the old scores until the last answer. */
export function LongerAnswers({ project, told, onScored }: { project: string; told: Longer; onScored: () => void }) {
  const { off } = useStudio();
  const address = `/projects/${project}/longer-answers`;
  const open = told.status !== "done";
  const { data, error, reload } = useLoaded<Longer | null>(open ? address : "");
  const [failed, setFailed] = useState("");
  const now = data ?? told;
  const busy = now.status === "waiting" || now.status === "running";
  useEffect(() => {
    if (!busy || off) return;
    const timer = window.setInterval(() => void reload(), FOLLOW_MS);
    return () => window.clearInterval(timer);
  }, [busy, off, reload]);
  const finished = open && now.status === "done";
  const seen = useRef(false);
  useEffect(() => {
    if (!finished || seen.current) return;
    seen.current = true;
    onScored();
  }, [finished, onScored]);
  if (now.status === "done") return null;
  const act = async (path: string) => {
    setFailed("");
    try {
      await post(`${address}${path}`, {});
    } catch (problem) {
      setFailed(messageOf(problem));
    }
    await reload();
  };
  return (
    <>
      {(failed || error) && <Notice tone="error">{failed || error}</Notice>}
      <div className="buttons others">
        <Button disabled={off} onClick={() => void act(busy ? "/stop" : "")}>{busy ? "Stop" : `Score again, free, up to ${minutes(now.seconds)}`}</Button>
        <span className="quiet" role="status">{longerSaid(now)}</span>
      </div>
    </>
  );
}
