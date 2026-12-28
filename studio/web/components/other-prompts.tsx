"use client";

import { useEffect, useRef, useState } from "react";
import { Button, Notice } from "@/components/kit";
import { messageOf, post } from "@/lib/api";
import { lasts } from "@/lib/format";
import { chosenOnTest, isScoring, leftSaid } from "@/lib/setups";
import { useStudio } from "@/lib/studio-context";
import type { OtherPrompts as Told } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const FOLLOW_MS = 2_000;

/** What is left before a version meets the best prompt. It goes once that prompt is chosen away from the test, and scored. */
export function OtherPrompts({ project, model, told, onScored }: { project: string; model: string; told: Told; onScored: () => void }) {
  const { off } = useStudio();
  const address = `/projects/${project}/other-prompts`;
  const open = told.left.length > 0;
  const { data, error, reload } = useLoaded<Told>(open ? `${address}?model=${encodeURIComponent(model)}` : "");
  const [failed, setFailed] = useState("");
  const now = data ?? told;
  const busy = open && isScoring(now);
  const again = chosenOnTest(now);
  useEffect(() => {
    if (!busy || off) return;
    const timer = window.setInterval(() => void reload(), FOLLOW_MS);
    return () => window.clearInterval(timer);
  }, [busy, off, reload]);
  const place = `${now.stage} ${now.left.length}`;
  const seen = useRef(place);
  useEffect(() => {
    if (place === seen.current) return;
    seen.current = place;
    onScored();
  }, [place, onScored]);
  if (!open || now.left.length === 0) return null;
  const act = async (path: string) => {
    setFailed("");
    try {
      await post(`${address}${path}`, { model });
    } catch (problem) {
      setFailed(messageOf(problem));
    }
    await reload();
    onScored();
  };
  return (
    <>
      {(failed || error) && <Notice tone="error">{failed || error}</Notice>}
      <div className="buttons others">
        {(busy || !now.cannot) && <Button disabled={off} onClick={() => void act(busy ? "/stop" : "")}>{busy ? "Stop" : `${again ? "Choose the best prompt again" : now.stage === "aside" ? "Find the best prompt" : "Score the best prompt"}, free${now.time ? `, ${lasts(now.time)}` : ""}`}</Button>}
        <span className="quiet" role="status">{again ? now.cannot || "On messages kept aside, so that the test only judges." : leftSaid(now)}</span>
      </div>
    </>
  );
}
