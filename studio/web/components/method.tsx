"use client";

import { Cell, Choice, Note, RadioCell, Row, Settings as SettingsGrid, Table } from "@/components/kit";
import { KEEP_LABELS, memory, minutes, SETTING_LABELS, settingValue, usd } from "@/lib/format";
import type { Estimate, Keep, Method, MethodId, Settings } from "@/lib/types";

type Tuned = Exclude<keyof Settings, "gpu" | "keep" | "method" | "seed">;
const CHOICES: Record<Tuned, number[]> = {
  epochs: [1, 2, 3, 4, 5, 6, 8, 10],
  learning_rate: [0.00001, 0.00002, 0.00005, 0.0001, 0.0002, 0.0003, 0.0005, 0.001],
  lora_rank: [4, 8, 16, 32, 64],
  batch_size: [1, 2, 4, 8, 16],
  noise: [0, 5, 10, 15],
};
const SEEDS = [42, 43, 44, 45, 46];
const HELP: Record<Exclude<keyof Settings, "gpu" | "method">, string> = {
  epochs: "How many times it reads all the examples.",
  learning_rate: "How far each step moves the weights.",
  lora_rank: "The size of the add-on. Larger learns more, and memorizes more.",
  batch_size: "Examples read at each step.",
  noise: "Random changes to the messages while it learns (NEFTune). 0 is off.",
  seed: "The order of the examples. Change it to see how much luck counts.",
  keep: "The step whose weights go in the model file.",
};
const WIDTH = 128;

/** The settings after a change of method: each one starts from its own learning rate. */
export const withMethod = (settings: Settings, method: Method): Settings => ({ ...settings, method: method.id, learning_rate: method.learning_rate });

/** The methods for one model on one machine. A figure that no real run has given yet says "about". */
export function MethodTable({ methods, estimates, paid, value, onChange }: {
  methods: Method[]; estimates: Estimate[]; paid: boolean; value: MethodId; onChange: (method: Method) => void;
}) {
  const guessed = estimates.some((one) => !one.measured || !one.memory_measured);
  return (
    <>
      <Table label="Training method" pick tall least={paid ? 880 : 760} columns={[{ label: "Method", width: 176 }, { label: "What it does" }, { label: "Training time", width: WIDTH, end: true }, { label: "Memory", width: WIDTH, end: true }, ...(paid ? [{ label: "Price", width: WIDTH, end: true }] : [])]}>
        {methods.map((method) => {
          const guess = estimates.find((one) => one.method === method.id)!;
          return (
            <Row key={method.id} selected={method.id === value}>
              <RadioCell group="method" value={method.id} checked={method.id === value} onPick={() => onChange(method)}>{method.name}</RadioCell>
              <Cell tone="quiet" tip={method.line}>{method.line}</Cell>
              <Cell end num>{guess.measured ? "" : "about "}{minutes(guess.expected_seconds)}</Cell>
              <Cell end num>{memory(guess.memory_gb, guess.memory_measured)}</Cell>
              {paid && <Cell end num>{guess.measured ? "" : "about "}{usd(guess.expected_usd)}</Cell>}
            </Row>
          );
        })}
      </Table>
      {guessed && <Note>“About” is an estimate from short tests. The other figures were measured on real runs.</Note>}
    </>
  );
}

/** Every setting that the chosen method uses, with what it does. */
export function MethodSettings({ method, value, disabled, onChange }: { method: Method; value: Settings; disabled?: boolean; onChange: (settings: Settings) => void }) {
  const shown = (Object.keys(CHOICES) as Tuned[]).filter((key) => key !== "lora_rank" || method.uses_rank);
  const options = (known: number[], current: number) => [...new Set([...known, current])].sort((a, b) => a - b).map((entry) => ({ value: String(entry), label: settingValue(entry) }));
  return (
    <SettingsGrid>
      {shown.map((key) => <Choice key={key} label={SETTING_LABELS[key]} help={HELP[key]} value={String(value[key])} disabled={disabled} onChange={(next) => onChange({ ...value, [key]: Number(next) })} options={options(CHOICES[key], value[key])} />)}
      <Choice label={SETTING_LABELS.keep} help={HELP.keep} value={value.keep} disabled={disabled} onChange={(keep) => onChange({ ...value, keep: keep as Keep })} options={(Object.keys(KEEP_LABELS) as Keep[]).map((entry) => ({ value: entry, label: KEEP_LABELS[entry] }))} />
      <Choice label={SETTING_LABELS.seed} help={HELP.seed} value={String(value.seed)} disabled={disabled} onChange={(seed) => onChange({ ...value, seed: Number(seed) })} options={options(SEEDS, value.seed)} />
    </SettingsGrid>
  );
}
