"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { Button, Confirm, Note } from "@/components/kit";
import { messageOf, post } from "@/lib/api";
import { count, minutes } from "@/lib/format";
import type { Version } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

type Offer = { refusal: string; games: number; seconds: number; held_out: number };
const pathOf = (version: Version) => `/pipelines/${version.pipeline_id}/loops/${version.loop}/mistakes`;
export const useMistakes = (version: Version) => useLoaded<Offer>(pathOf(version)).data;

/** Starts with the games, which are free. The training has its own price and its own click. */
export function LearnFromMistakes({ version, offer, onProblem }: { version: Version; offer: Offer; onProblem: (text: string) => void }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const start = async () => {
    setBusy(true);
    onProblem("");
    try {
      const { id } = await post<{ id: string }>(pathOf(version), {});
      router.push(`/run/?id=${id}`);
    } catch (problem) {
      onProblem(messageOf(problem));
      setBusy(false);
    }
  };
  if (offer.refusal) return <Button disabled tip={offer.refusal}>Learn from its mistakes</Button>;
  return (
    <Confirm title={`Let version ${version.version} learn from its mistakes?`} action="Play the games, free" keep="Not now" onConfirm={() => void start()} trigger={<Button disabled={busy}>{busy ? "Starting…" : "Learn from its mistakes"}</Button>}>
      It plays {count(offer.games)} new games on this Mac, plugged in, in about {minutes(offer.seconds)}. Code corrects its mistakes, then you see the price before any training. This was measured on one game, with one training: another can give less.
    </Confirm>
  );
}

export const WhyNot = ({ version, children }: { version: number; children: string }) => <Note>Version {version} can&apos;t learn from its mistakes. {children}</Note>;
