"use client";

import { useState } from "react";
import { Answer, Button, ButtonLink, Fold, Note, Paragraph, Refusal, Section } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { Changes } from "@/components/steps/price";
import { messageOf, post } from "@/lib/api";
import { count, day, ended, firstSentence, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Benchmark, Proposal } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

export function ProposeStep({ step, run, follow }: StepProps) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const { off, project } = useStudio();
  const stays = project?.stays_here ?? true;
  const { data } = useLoaded<Benchmark>(step.status === "done" ? `/projects/${run.pipeline!.project}/benchmark` : "");
  const line = data?.lines.find((entry) => entry.pipeline_id === run.pipeline!.id && entry.loop === step.loop);
  if (step.status !== "done")
    return <StepPage><Answer title={step.status === "running" ? "Claude is reading the results" : step.status === "skipped" ? "No proposal for this version" : "No proposal yet"}>It reads the settings, the curves, the whole scores and {stays ? "counts from the messages kept aside, not the messages" : "the messages kept aside"}. It never sees the test messages or their scores by type, and it can&apos;t start anything.</Answer></StepPage>;
  const { id, loop, next_version } = run.pipeline!;
  const proposal = step.outputs as unknown as Proposal & { at?: string };
  const stops = proposal.action === "stop";
  const price = proposal.settings.gpu === "mac" ? "Free, on this Mac" : `The GPU costs about ${usd(proposal.expected_usd)}, ${usd(proposal.worst_usd)} at most`;
  const last = step.loop >= loop;
  const offer = last ? next_version : null;
  const accept = async () => {
    setBusy(true);
    setError("");
    try {
      await post(`/pipelines/${id}/accept`, { claude_usd: offer!.claude_usd, new_examples: offer!.new_examples });
      follow();
    } catch (problem) {
      setError(messageOf(problem));
      setBusy(false);
    }
  };
  const examples = offer ? offer.new_examples : proposal.new_examples;
  const fewer = offer && !offer.refusal && examples < proposal.new_examples;
  const next = examples > 0 ? `If you prepare it, Claude first writes the ${count(examples)} examples. You then approve them, and the price.` : "If you prepare it, you see its price, then approve it.";
  const plan = offer && offer.claude_usd > 0 ? ` Claude can use up to ${usd(offer.claude_usd)} of your plan.` : "";
  const [reason, more] = firstSentence(proposal.reason);
  const [gain, doubts] = firstSentence(proposal.expected_gain);
  const corrections = step.corrections ?? [];
  const written = [proposal.diagnosis, more, doubts, !stops && proposal.new_examples > 0 && proposal.focus ? `The new examples would cover: ${ended(proposal.focus)}` : ""].filter(Boolean);
  const text = (
    <Fold title={corrections.length > 0 ? "What Claude wrote before these corrections" : "What Claude read in the results"}>
      {written.map((part) => <Paragraph key={part}>{part}</Paragraph>)}
      <Note>Written by {proposal.model}{proposal.at && `, ${day(proposal.at)}`}.</Note>
    </Fold>
  );
  const actions = offer
    ? <><ButtonLink href="/new/">Choose my own</ButtonLink><Button kind="main" disabled={busy || off || Boolean(offer.refusal)} onClick={() => void accept()}>Prepare this version</Button></>
    : last && <ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>;
  return (
    <StepPage actions={actions}>
      {(error || offer?.refusal) && <Refusal>{error || offer?.refusal}</Refusal>}
      <Answer title={stops ? "Claude advises to stop here" : examples > 0 ? `Claude proposes a version with ${count(examples)} new examples` : "Claude proposes another version"}>{reason} {line?.lost && `${line.label} ${line.lost.said}.`}</Answer>
      {line?.so_far[data!.main_test] && <Note reading>{line.so_far[data!.main_test]}. This proposal was written before that comparison.</Note>}
      {fewer && <Note reading>Claude asked for {count(proposal.new_examples)} new examples. {examples > 0 ? `${count(examples)} is the most that` : "None of them"} still fits in the limit you set for Claude.</Note>}
      {!stops && <Section title="What changes"><Changes proposal={{ ...proposal, new_examples: examples }} gain={`${ended(gain)} ${price}.${plan}`} /></Section>}
      {corrections.length > 0 ? <Section title="What Claude read in the results">{corrections.map((part) => <Paragraph key={part}>{part}</Paragraph>)}{text}</Section> : text}
      <Note>{offer && `${next} `}Nothing starts without your approval.</Note>
    </StepPage>
  );
}
