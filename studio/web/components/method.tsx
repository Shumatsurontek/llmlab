"use client";

import { BoxCell, Cell, Choice, Note, OutLink, RadioCell, Row, Settings as SettingsGrid, Table } from "@/components/kit";
import { KEEP_LABELS, memory, minutes, percent, plural, REGION_NAMES, SETTING_LABELS, settingOf, usd } from "@/lib/format";
import type { Estimate, Keep, Method, MethodId, Region, Setting, Settings, Stopping, Studio } from "@/lib/types";
import { AUTOMATIC, limitsOn, type Where, pickOf } from "@/lib/run-form";

export type Tuned = Exclude<Setting, "gpu" | "method">;
type Counted = Exclude<Tuned, "keep" | "region">;
export const LEARNING: Tuned[] = ["epochs", "learning_rate", "lora_rank", "batch_size", "noise", "seed"];
export const ENDING: Tuned[] = ["patience", "checks", "most_minutes"];
export const RENTED: Tuned[] = ["region", "cores", "memory_gb"];
export const CHOICES: Record<Counted, number[]> = {
  epochs: [1, 2, 3, 4, 5, 6, 8, 10],
  learning_rate: [0.00001, 0.00002, 0.00005, 0.0001, 0.0002, 0.0003, 0.0005, 0.001],
  lora_rank: [4, 8, 16, 32, 64],
  batch_size: [1, 2, 4, 8, 16],
  noise: [0, 5, 10, 15],
  seed: [42, 43, 44, 45, 46],
  patience: [0, 1, 2, 3, 4, 5],
  checks: [4, 8, 16, 32],
  most_minutes: [0, 10, 20, 30, 60, 90, 120, 180],
  cores: [2, 4, 8, 16],
  memory_gb: [16, 32, 64],
};
export const REGIONS: Record<Region, string> = { any: REGION_NAMES.any, eu: `${REGION_NAMES.eu}, 15% more`, us: `${REGION_NAMES.us}, 15% more` };
const HELP: Record<Tuned, string> = {
  epochs: "How many times it reads all the examples.",
  learning_rate: "How far each step moves the weights.",
  lora_rank: "The size of the add-on. Larger learns more, and memorizes more.",
  batch_size: "Examples read at each step.",
  noise: "Random changes to the messages while it learns (NEFTune). 0 is off.",
  seed: "The order of the examples. Change it to see how much luck counts.",
  keep: "The best has the lowest error on unseen examples.",
  patience: "Checks during training, in a row, without a lower error on unseen examples.",
  checks: "More checks during training find the best step more precisely, and take longer.",
  most_minutes: "It ends in time and keeps its best step.",
  region: "Where your examples are read.",
  cores: "They prepare the text for the graphics card.",
  memory_gb: "The model passes through it before training.",
};
const LONG_LIMIT = "It ends in time and keeps its best step. 2 and 3 hours are for long texts, and can raise the highest price.";
const WIDTH = 128;

const said = (key: Tuned, value: string | number) => (key === "region" ? REGIONS[value as Region] : key === "keep" ? KEEP_LABELS[value as Keep] : settingOf(key, value));
function optionsOf(key: Tuned, settings: Settings) {
  const now = settings[key];
  const known: (string | number)[] = key === "region" ? Object.keys(REGIONS) : key === "keep" ? Object.keys(KEEP_LABELS) : [...new Set([...(key === "most_minutes" ? limitsOn(settings.gpu, CHOICES[key]) : CHOICES[key]), Number(now)])].sort((a, b) => a - b);
  return known.map((value) => ({ value: String(value), label: said(key, value) }));
}

/** Some settings, each with what it does. A method without a rank doesn't show it. */
export function Pickers({ keys, method, value, disabled, onChange, children }: {
  keys: Tuned[]; method: Method; value: Settings; disabled?: boolean; onChange: (settings: Settings) => void; children?: React.ReactNode;
}) {
  const next = (key: Tuned, chosen: string) => onChange({ ...value, [key]: key === "keep" || key === "region" ? chosen : Number(chosen) });
  return (
    <SettingsGrid>
      {keys.filter((key) => key !== "lora_rank" || method.uses_rank).map((key) => (
        <Choice key={key} label={SETTING_LABELS[key]} help={key === "most_minutes" && value.gpu !== "mac" ? LONG_LIMIT : HELP[key]} value={String(value[key])} disabled={disabled} onChange={(chosen) => next(key, chosen)} options={optionsOf(key, value)} />
      ))}
      {children}
    </SettingsGrid>
  );
}

/** The methods for one model on one machine. A figure that no real run has given yet says "about", and a machine
 *  that nobody has tried shows only what it can cost at most. */
/** `several` turns the choice into boxes, up to its `most`. */
export type Several = { picked: MethodId[]; most: number; onTick: (method: MethodId, on: boolean) => void };
export function MethodTable({ methods, usual, estimates, paid, tried, value, several, onChange }: {
  methods: Method[]; usual: MethodId; estimates: Estimate[]; paid: boolean; tried: boolean; value: MethodId; several?: Several; onChange: (method: Method) => void;
}) {
  const guessed = tried && estimates.some((one) => !one.measured || !one.memory_measured);
  return (
    <>
      <Table label="Training method" look="ways" pick tall least={paid ? 880 : 700} columns={[{ label: "Method", width: 176 }, { label: "What it does" }, { label: "Training time", width: WIDTH, end: true }, { label: "Memory", width: WIDTH, end: true }, ...(paid ? [{ label: tried ? "Price" : "At most", width: WIDTH, end: true }] : [])]}>
        {methods.map((method) => {
          const guess = estimates.find((one) => one.method === method.id)!;
          return (
            <Row key={method.id} selected={several ? undefined : method.id === value} off={several && several.picked.length >= several.most && !several.picked.includes(method.id)}>
              {several ? (
                <BoxCell checked={several.picked.includes(method.id)} disabled={Boolean(guess.lacks_memory) || !guess.fits || (several.picked.length >= several.most && !several.picked.includes(method.id))} note={method.id === usual ? "usual" : undefined} onChange={(on) => several.onTick(method.id, on)}>{method.name}</BoxCell>
              ) : <RadioCell group="method" value={method.id} checked={method.id === value} disabled={Boolean(guess.lacks_memory) || !guess.fits} note={method.id === usual ? "usual" : undefined} onPick={() => onChange(method)}>{method.name}</RadioCell>}
              <Cell tone="quiet" tip={guess.lacks_memory || method.line}>{guess.lacks_memory ? "Needs more memory than this machine has." : guess.fits ? method.line : "Takes longer than the time it has."}</Cell>
              <Cell end num tone={tried ? undefined : "quiet"}>{!tried ? "Not tried yet" : `${guess.measured ? "" : "about "}${minutes(guess.expected_seconds)}`}</Cell>
              <Cell end num>{memory(guess.memory_gb, guess.memory_measured)}</Cell>
              {paid && <Cell end num>{!tried ? usd(guess.worst_usd) : `${guess.measured ? "" : "about "}${usd(guess.expected_usd)}`}</Cell>}
            </Row>
          );
        })}
      </Table>
      {guessed && <Note>“About” is an estimate from short tests. The other figures were measured on real runs.</Note>}
    </>
  );
}

const ENOUGH_RUNS = 5;
const [USUAL_PATIENCE, FASTER_PATIENCE] = [3, 2];
const PATIENCE = [1, FASTER_PATIENCE, USUAL_PATIENCE, 0];
export const patienceSaid = (patience: number) => (patience === 0 ? "Never, it does every step" : `${patience} ${patience === 1 ? "check" : "checks"} without progress`);

/** When a training ends by itself, with what each choice would have done on the finished runs of this studio. */
export function PatienceTable({ stopping, value, disabled, onChange }: { stopping: Stopping | undefined; value: number; disabled: boolean; onChange: (patience: number) => void }) {
  const known = stopping && stopping.runs >= ENOUGH_RUNS ? stopping : undefined;
  return (
    <>
      <Table label="When to stop" pick tall least={0} columns={[{ label: "Stop after, with no progress" }, ...(known ? [{ label: "Kept best", width: 88, end: true }, { label: "Saved", width: 64, end: true }] : [])]}>
        {(PATIENCE.includes(value) ? PATIENCE : [...PATIENCE, value]).map((patience) => {
          const seen = known?.rows.find((row) => row.patience === patience);
          return (
            <Row key={patience} selected={patience === value}>
              <RadioCell group="patience" value={String(patience)} checked={patience === value} disabled={disabled} note={{ [USUAL_PATIENCE]: "usual", [FASTER_PATIENCE]: "faster" }[patience]} onPick={() => onChange(patience)}>{patience === 0 ? "Never" : plural(patience, "check")}</RadioCell>
              {seen && <Cell end num>{seen.kept_best} of {known!.runs}</Cell>}
              {seen && <Cell end num>{seen.saved < 0.005 ? "None" : percent(seen.saved)}</Cell>}
            </Row>
          );
        })}
      </Table>
      {known && <Note>Replayed on the curves of your {known.runs} finished trainings that did every step: how often the best step was kept, and the share of steps saved.</Note>}
    </>
  );
}

/** The graphics cards to rent, with what this run can cost on each. */
export function CardTable({ studio, estimates, value, tried, onChange }: { studio: Studio; estimates: Estimate[]; value: Settings; tried: (id: string) => boolean; onChange: (pick: Where) => void }) {
  const pick = pickOf(value);
  const taken = estimates.find((one) => one.automatic && one.method === value.method)!;
  const nameOf = (id: string) => studio.gpus.find((card) => card.id === id)!.name.replace("Modal, ", "");
  const need = estimates.find((one) => one.gpu === value.gpu && one.method === value.method);
  return (
    <>
      <Table label="Graphics card" look="cards" pick tall least={620} columns={[{ label: "Graphics card" }, { label: "Memory", width: 96, end: true }, { label: "Per minute", width: 112, end: true }, { label: "This run", width: 144, end: true }, { label: "At most", width: 96, end: true }]}>
        <Row selected={pick === AUTOMATIC}>
          <RadioCell group="card" value={AUTOMATIC} checked={pick === AUTOMATIC} note={`the ${nameOf(taken.gpu)}`} onPick={() => onChange(AUTOMATIC)}>Automatic</RadioCell>
          <Cell end num>{studio.gpus.find((card) => card.id === taken.gpu)!.memory_gb} GB</Cell>
          <Cell end num>${taken.usd_per_minute.toFixed(3)}</Cell>
          <Cell end num tone={taken.lacks_memory ? "quiet" : undefined} tip={taken.lacks_memory || undefined}>{taken.lacks_memory ? "Too small" : `${minutes(taken.expected_seconds)}, ${usd(taken.expected_usd)}`}</Cell>
          <Cell end num>{usd(taken.worst_usd)}</Cell>
        </Row>
        {studio.gpus.filter((card) => card.place === "modal").map((card) => {
          const guess = estimates.find((one) => one.gpu === card.id && one.method === value.method)!;
          return (
            <Row key={card.id} selected={card.id === pick}>
              <RadioCell group="card" value={card.id} checked={card.id === pick} disabled={Boolean(guess.lacks_memory)} onPick={() => onChange(card.id)}>{nameOf(card.id)}</RadioCell>
              <Cell end num>{card.memory_gb} GB</Cell>
              <Cell end num>${guess.usd_per_minute.toFixed(3)}</Cell>
              <Cell end num tone={tried(card.id) && !guess.lacks_memory ? undefined : "quiet"} tip={guess.lacks_memory || undefined}>{guess.lacks_memory ? "Too small" : tried(card.id) ? `${minutes(guess.expected_seconds)}, ${usd(guess.expected_usd)}` : "Not tried yet"}</Cell>
              <Cell end num>{usd(guess.worst_usd)}</Cell>
            </Row>
          );
        })}
      </Table>
      <Note>Automatic takes the cheapest card with enough memory and time, never one that is not tried yet.</Note>
      {need && <Note>This run needs {memory(need.memory_gb, need.memory_measured)} of memory on the card. The price includes the processor and the memory below. If Modal moves the run to another machine, it goes on from its last check during training, in the time that is left.</Note>}
    </>
  );
}
export const WaitForACard = ({ minutes, budget }: { minutes: number; budget: string }) => <Note>If no card is free within {minutes} minutes, the run stops. Only <OutLink href={budget}>a budget set at Modal</OutLink> is a hard limit.</Note>;
export const UntriedOnModal = () => <Note>Stopping early and going on from a saved step have worked on this Mac. They haven’t been tried yet on a real Modal machine. The time limit, and so the highest price, doesn’t depend on them.</Note>;
