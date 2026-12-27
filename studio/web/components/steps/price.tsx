"use client";

import { useEffect, useState } from "react";
import { Answer, Button, Cell, Choice, Fold, Loading, Note, Notice, RadioCell, Refusal, Row, Section, Settings as SettingsGrid, Table } from "@/components/kit";
import { StepPage } from "@/components/page";
import { withMethod } from "@/lib/run-form";
import type { StepProps } from "@/components/steps";
import { ENDING, LEARNING, patienceSaid, Pickers, RENTED, UntriedOnModal, WaitForACard } from "@/components/method";
import { get, messageOf, post } from "@/lib/api";
import { count, ended, limitUsd, lower, memory, minutes, SETTING_LABELS, settingOf, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import { useNarrow } from "@/lib/use-narrow";
import type { Job, Place, Plan, Proposal, Settings } from "@/lib/types";

const JOBS: Record<Job["kind"], string> = { train: "Train", export: "Make the model file", score: "Score", benchmark: "More benchmarks" };
/** A refusal can end by itself: the battery charges, or another job finishes. */
const REFUSED_RETRY_MS = 15_000;
const WIDTH = 140;
const NUMBERS = ["Expected", "At most"].map((label) => ({ label, width: WIDTH, end: true }));
const price = (value: number) => (value > 0 ? usd(value) : "Free");
const noteOf = (place: Place) => place.lacks_memory ? "not enough memory for this training" : [place.gpu === "mac" ? "plugged in, the fans will run" : "your examples go to Modal", place.measured ? "" : "time is a guess"].filter(Boolean).join(", ");

export function Changes({ proposal, gain }: { proposal: Proposal; gain?: string }) {
  const phone = useNarrow();
  const changed = (Object.keys(SETTING_LABELS) as (keyof Settings)[]).filter((key) => proposal.settings[key] !== proposal.previous[key]);
  if (changed.length === 0 && proposal.new_examples === 0) return null;
  return (
    <>
      <Table label="What changes" least={0} columns={[{ label: "Setting", width: phone ? "46%" : 240 }, { label: "Now", width: phone ? "22%" : WIDTH }, { label: "Proposed" }]}>
        {changed.map((key) => <Row key={key}><Cell>{SETTING_LABELS[key]}</Cell><Cell num tone="quiet">{settingOf(key, proposal.previous[key])}</Cell><Cell num>{settingOf(key, proposal.settings[key])}</Cell></Row>)}
        {proposal.new_examples > 0 && <Row><Cell>New examples</Cell><Cell num tone="quiet">0</Cell><Cell num>{proposal.new_examples}</Cell></Row>}
      </Table>
      {gain && <Note reading>Expected gain: {gain}</Note>}
      {!gain && proposal.new_examples > 0 && proposal.focus && <Note reading>The new examples cover: {ended(proposal.focus)}</Note>}
    </>
  );
}

export function PriceStep({ step, run, follow }: StepProps) {
  const offered = step.outputs as Partial<Plan>;
  const [plan, setPlan] = useState<Plan | null>(offered.jobs ? (offered as Plan) : null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const waiting = step.status === "waiting";
  const { id, trainer, steps, config } = run.pipeline!;
  const { studio, off } = useStudio();

  useEffect(() => {
    if (offered.jobs) setPlan(offered as Plan);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step.status, step.loop, step.ended_at]);

  const change = async (next: Settings) => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const query = new URLSearchParams(Object.entries(next).map(([key, value]) => [key, String(value)]));
      setPlan(await get<Plan>(`/pipelines/${id}/price?${query}`));
    } catch (problem) {
      setError(messageOf(problem));
    }
    setBusy(false);
  };
  const refused = waiting && plan !== null && !plan.allowed;
  useEffect(() => {
    if (!refused) return;
    const timer = window.setInterval(() => void change(plan.settings), REFUSED_RETRY_MS);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refused, plan?.settings]);
  const start = async () => {
    setBusy(true);
    setError("");
    try {
      await post(`/pipelines/${id}/price`, { settings: plan!.settings, approved_usd: plan!.worst_usd });
      follow();
    } catch (problem) {
      setError(messageOf(problem));
    }
    setBusy(false);
  };

  if (!plan)
    return <StepPage>{error && <Notice tone="error">{error}</Notice>}{step.status === "running" ? <Loading /> : <Answer title="No price yet">You see the time and the price here before anything starts.</Answer>}</StepPage>;
  const { settings, proposal } = plan;
  const locked = !waiting;
  const method = studio?.methods.find((entry) => entry.id === settings.method);
  const place = plan.places.find((entry) => entry.gpu === settings.gpu);
  const free = plan.worst_usd === 0;
  const shown = plan.places.filter((entry) => entry.gpu === settings.gpu || entry.measured || studio?.gpus.some((machine) => machine.id === entry.gpu && machine.tried));
  const data = steps.find((entry) => entry.loop === step.loop && entry.name === "approve")?.outputs as { train?: number; validation?: number } | undefined;
  const money = free ? "Nothing to pay." : `It stops by itself before ${usd(plan.worst_usd)}. You have spent ${usd(plan.spent_usd)} of ${limitUsd(plan.budget_usd)}${trainer === "fake" ? ", in simulated dollars" : ""}.`;
  const from = plan.goes_on_from ?? 0;
  const reaches = plan.reaches_step ?? plan.total_steps;
  const cut = reaches < plan.total_steps ? ` Your time limit ends it at about step ${count(reaches)} of ${count(plan.total_steps)}.` : "";
  const title = from > 0 && waiting ? `Ready to go on from step ${count(from)} of ${count(plan.total_steps)}` : proposal && waiting ? "Claude proposes the next version" : `${waiting ? "Ready to train" : "Trained"} on ${count(data?.train ?? 0)} examples${data?.validation ? `${waiting ? " and check on" : ", checked on"} ${count(data.validation)} others` : ""}`;
  return (
    <StepPage actions={waiting && <Button kind="main" disabled={busy || off || !plan.allowed} onClick={() => void start()}>{free ? "Start on this Mac, free" : `Spend up to ${usd(plan.worst_usd)}`}</Button>}>
      <Answer title={title}>{proposal ? `${proposal.reason} Expected gain: ${ended(proposal.expected_gain)}` : `${minutes(plan.expected_seconds)} in all, ${minutes(plan.train_seconds)} of them training.${cut} ${money}`}</Answer>
      {proposal && <><Changes proposal={proposal} /><Note>{minutes(plan.expected_seconds)} in all.{cut} {money}</Note></>}
      <Table label="Where to train" pick tall top columns={[{ label: "Train on" }, { label: "Training", width: WIDTH, end: true }, { label: "With scoring", width: WIDTH, end: true }, ...NUMBERS]}>
        {shown.map((place) => (
          <Row key={place.gpu} selected={place.gpu === settings.gpu}>
            <RadioCell group="place" value={place.gpu} checked={place.gpu === settings.gpu} disabled={locked} note={noteOf(place)} onPick={() => void change(place.settings)}>{place.name}</RadioCell>
            <Cell end num>{minutes(place.train_seconds)}</Cell><Cell end num>{minutes(place.expected_seconds)}</Cell><Cell end num>{price(place.expected_usd)}</Cell><Cell end num>{price(place.worst_usd)}</Cell>
          </Row>
        ))}
      </Table>
      {waiting && settings.gpu !== "mac" && studio && <WaitForACard minutes={studio.limits.card_minutes} budget={studio.prices.budget_page} />}
      {waiting && settings.gpu !== "mac" && (settings.patience > 0 || from > 0) && <UntriedOnModal />}
      {error && <Refusal>{error}</Refusal>}
      {!plan.allowed && waiting && <Refusal calm={plan.refusal === studio?.training_off}>{plan.refusal}</Refusal>}
      <Section title={waiting ? "What will run" : "What was approved"}>
        <Table label="Jobs" columns={[{ label: "Job" }, { label: "Machine", width: WIDTH }, { label: "Expected time", width: WIDTH, end: true }, ...NUMBERS]}>
          {plan.jobs.map((job) => (
            <Row key={job.kind}>
              <Cell>{job.kind === "benchmark" ? config.benchmarks.map((one, index) => (index ? lower : String)(studio?.benchmark_names[one] ?? one)).join(", ") || JOBS.benchmark : JOBS[job.kind]}</Cell><Cell tone="quiet">{plan.places.find((place) => place.gpu === job.gpu)?.name}</Cell>
              <Cell end num>{minutes(job.expected_seconds)}</Cell><Cell end num>{price(job.expected_usd)}</Cell><Cell end num>{price(job.worst_usd)}</Cell>
            </Row>
          ))}
          <Row total><Cell>Total</Cell><Cell /><Cell end num>{minutes(plan.expected_seconds)}</Cell><Cell end num>{price(plan.expected_usd)}</Cell><Cell end num>{price(plan.worst_usd)}</Cell></Row>
        </Table>
      </Section>
      {studio && method && (
        <Fold title={[`Method: ${method.name}`, method.uses_rank && `rank ${settings.lora_rank}`, `${count(settings.epochs)} passes`, settings.patience > 0 && `stops after ${patienceSaid(settings.patience)}`].filter(Boolean).join(", ")}>
          <SettingsGrid>
            <Choice label={SETTING_LABELS.method} help={method.line} value={method.id} disabled={locked} onChange={(next) => void change(withMethod(settings, studio.methods.find((entry) => entry.id === next)!))} options={studio.methods.map((entry) => ({ value: entry.id, label: entry.name }))} />
          </SettingsGrid>
          <Pickers keys={[...LEARNING, "keep", ...ENDING, ...(place?.gpu === "mac" ? [] : RENTED)]} method={method} value={settings} disabled={locked} onChange={(next) => void change(next)} />
          {from > 0 && <Note>Only the machine, the early stop and the time limit can change without starting again from step 1.</Note>}
          {place?.memory_gb !== undefined && <Note>It uses {memory(place.memory_gb, place.memory_measured)} of memory{place.gpu === "mac" ? " on this Mac" : ""}.</Note>}
        </Fold>
      )}
      {!config.score_tests && <Note>This version is scored on the messages kept aside only. You can show it the tests later, from Benchmark, Versions.</Note>}
    </StepPage>
  );
}
