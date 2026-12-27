"use client";

import { Answer, Button, ButtonLink, Fold, Groups, Loading, LongField, Note, Picker, Refusal } from "@/components/kit";
import { ChecksTable } from "@/components/checks";
import { CHOICES, REGIONS } from "@/components/method";
import { JudgeNotice } from "@/components/judge-notice";
import { NothingToLearn } from "@/components/nothing-to-learn";
import { MadeOf } from "@/components/made-of";
import { Page } from "@/components/page";
import { nameOf as claudeName } from "@/components/saphira";
import { PromptsFirst } from "@/components/prompts-first";
import { Squirrel } from "@/components/squirrel";
import { count, KEEP_LABELS, METHOD_NAMES, minutes, modelName, plural, settingOf, settingValue, upper, usd } from "@/lib/format";
import { AUTOMATIC, limitsOn, MOST_FOCUS, type Where, pickOf, withMachine, withMethod, type RunForm, type RunStart } from "@/lib/run-form";
import { useBenchmark } from "@/lib/studio-context";
import type { AdvisedRun, BenchmarkLine, MethodId, Setting, Settings } from "@/lib/types";

type Key = Setting | "model" | "examples" | "focus" | "scored" | "weights" | "loops" | "claude";
const MAIN: Key[] = ["method", "learning_rate", "lora_rank", "model", "examples", "focus", "epochs", "gpu", "batch_size", "scored"];
const REST: Key[] = ["patience", "checks", "most_minutes", "region", "cores", "memory_gb", "keep", "seed", "noise", "weights", "loops", "claude"];
const LABELS: Record<Key, string> = {
  method: "Method", learning_rate: "Learning rate", lora_rank: "LoRA rank", model: "Model", examples: "Examples", focus: "New ones cover", epochs: "Passes", gpu: "Train on", batch_size: "Batch size",
  patience: "Stop early", checks: "Checks during training", most_minutes: "Time limit", region: "Region", cores: "Processor cores", memory_gb: "Machine memory", scored: "Score it on", keep: "Step kept", seed: "Seed", noise: "Noise", weights: "Trained weights", loops: "Versions, at most", claude: "Claude model",
};
/** The settings that the question of the run depends on, as a sentence names them. */
const ASKED: Partial<Record<Key, string>> = { model: "the model", method: "the method", learning_rate: "the learning rate", lora_rank: "the rank", examples: "the examples", epochs: "the passes" };
const MINUTE = 60;

const listed = (names: string[]) => (names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : (names[0] ?? ""));
const numbers = (key: Key, known: number[], now: number) => [...new Set([...known, now])].sort((a, b) => a - b).map((value) => ({ value: String(value), label: settingOf(key, value) }));

/** The values and the choices of each setting, whatever the reason behind them. */
function useSettings(form: RunForm, first: RunStart, run: AdvisedRun, base: BenchmarkLine | undefined) {
  const { studio, settings, setSettings, ready, project } = form;
  const nameOf = (id: string) => modelName(studio.models, id);
  const machine = (pick: Where) => (pick === AUTOMATIC ? "Modal, automatic" : studio.gpus.find((entry) => entry.id === pick)!.name);
  const textOf = (from: Settings) => ({ ...Object.fromEntries(Object.entries(from).map(([key, value]) => [key, String(value)])), gpu: pickOf(from) }) as Record<Setting, string>;
  const amount = (value: number) => (value === 0 ? `The ${count(ready)} you have` : ready > 0 ? `${count(value)} more` : `${count(value)} new ones`);
  const scores = { tests: "The tests", aside: "Messages kept aside only" };
  const kept = { deleted: "Delete after the export", kept: `Keep, ${form.chosen.download_gb.toFixed(1)} GB more` };
  const now: Record<Key, string> = {
    ...textOf(settings),
    model: form.chosen.id, examples: String(form.examples), focus: form.focus, scored: form.scored, weights: form.weights, loops: String(form.loops), claude: form.claude,
  };
  const starting = project.stays_here ? withMachine(first.settings, "mac", studio) : first.settings;
  const advised: Record<Key, string> = {
    ...textOf(starting),
    model: first.model, examples: String(project.writable ? first.examples : 0), focus: first.focus, scored: "tests", weights: "deleted", loops: "1", claude: studio.claude_models[0]!,
  };
  const method = (id: string) => studio.methods.find((entry) => entry.id === id)!;
  const set = (key: Key, value: string) => {
    if (key === "model") form.setModel(value);
    else if (key === "examples") form.setExamples(Number(value));
    else if (key === "focus") form.setFocus(value);
    else if (key === "scored") form.setScored(value);
    else if (key === "weights") form.setWeights(value);
    else if (key === "loops") form.setLoops(Number(value));
    else if (key === "claude") form.setClaude(value);
    else if (key === "method") setSettings(withMethod(settings, method(value)));
    else if (key === "gpu") setSettings(withMachine(settings, value as Where, studio));
    else setSettings({ ...settings, [key]: key === "keep" || key === "region" ? value : Number(value) });
  };
  const putBack = (key: Key) => {
    if (key === "method") setSettings({ ...settings, method: starting.method, learning_rate: starting.learning_rate });
    else if (key === "gpu") setSettings({ ...settings, gpu: starting.gpu, auto_card: starting.auto_card, batch_size: starting.batch_size });
    else set(key, advised[key]);
  };
  const putAllBack = () => {
    setSettings(starting);
    for (const key of ["model", "examples", "focus", "scored", "weights", "loops", "claude"] as Key[]) set(key, advised[key]);
  };
  const words = (key: Key, value: string): string => {
    if (key === "model") return nameOf(value);
    if (key === "examples") return amount(Number(value));
    if (key === "gpu") return machine(value as Where);
    if (key === "scored") return scores[value as keyof typeof scores];
    if (key === "weights") return kept[value as keyof typeof kept];
    if (key === "learning_rate") return settingValue(Number(value));
    if (key === "claude") return claudeName(value);
    return settingOf(key, value);
  };
  const options = (key: Key): { value: string; label: string }[] => {
    if (key === "model") return studio.models.map((entry) => ({ value: entry.id, label: `${entry.name}${entry.tried ? "" : ", not tried here yet"}` }));
    if (key === "method") return studio.methods.map((entry) => ({ value: entry.id, label: entry.name }));
    if (key === "gpu") return form.machines.flatMap((entry): Where[] => (entry.id === "mac" && !project.stays_here ? [entry.id, AUTOMATIC] : [entry.id])).map((pick) => ({ value: pick, label: machine(pick) }));
    if (key === "examples") return form.amounts.map((value) => ({ value: String(value), label: amount(value) }));
    if (key === "scored") return Object.entries(scores).map(([value, label]) => ({ value, label }));
    if (key === "weights") return Object.entries(kept).map(([value, label]) => ({ value, label }));
    if (key === "keep") return Object.entries(KEEP_LABELS).map(([value, label]) => ({ value, label }));
    if (key === "region") return Object.entries(REGIONS).map(([value, label]) => ({ value, label }));
    if (key === "loops") return Array.from({ length: studio.limits.max_loops }, (_, index) => ({ value: String(index + 1), label: String(index + 1) }));
    if (key === "claude") return studio.claude_models.map((name) => ({ value: name, label: claudeName(name) }));
    const known = CHOICES[key as keyof typeof CHOICES];
    return numbers(key, key === "most_minutes" ? limitsOn(settings.gpu, known) : known, settings[key as keyof typeof CHOICES]);
  };
  /** What the version it follows used, or nothing when it is the same. */
  const before = (key: Key): string => {
    if (!base?.settings) return "";
    if (key === "model") return base.model === now.model ? "" : nameOf(base.model);
    if (key === "examples") return run.same_examples && form.examples === 0 ? "" : `${count(base.examples!)} to learn from`;
    if (key === "lora_rank" && base.settings.method === "full") return settings.method === "full" ? "" : "Not used";
    if (!(key in base.settings)) return "";
    const value = textOf(base.settings)[key as Setting];
    return value === now[key] ? "" : words(key, value);
  };
  const changes = (key: Key): boolean => {
    if (!base?.settings) return false;
    if (key === "model") return base.model !== first.model;
    if (key === "examples") return !run.same_examples || first.examples !== 0;
    if (key === "focus") return true;
    if (key === "lora_rank" && (base.settings.method === "full") !== (first.settings.method === "full")) return true;
    return key in base.settings && textOf(base.settings)[key as Setting] !== advised[key];
  };
  return { now, advised, set, putBack, putAllBack, words, options, before, changes };
}

/** The reason that the studio gives when Saphira gave none. */
function usually(key: Key, form: RunForm, base: BenchmarkLine | undefined, same: boolean): string {
  const theirs = base ? `version ${base.version}` : "";
  const { studio, settings, project } = form;
  if (key === "gpu") {
    if (project.stays_here) return "These examples must stay on this Mac.";
    if (settings.gpu !== "mac") return `The cheapest card with enough memory and time: the ${form.card.name.replace("Modal, ", "")}.`;
    const [here, there] = [form.guess, form.guessOn(form.taken)];
    const less = here.expected_seconds - there.expected_seconds;
    return `Free. Modal ${less >= MINUTE ? `takes about ${minutes(less)} less` : "isn't faster here"} and costs about ${usd(there.expected_usd)}.`;
  }
  if (key === "batch_size") return `The usual value on ${studio.gpus.find((entry) => entry.id === settings.gpu)!.name.replace("This", "this")}.${same || !base ? "" : ` It also differs from ${theirs}, so the comparison isn't perfect.`}`;
  if (key === "scored") {
    if (project.game) return `${count(project.game.games)} whole games that decide which version is better, then the general questions.`;
    const test = project.tests.find((entry) => entry.id === project.main_test)!;
    return `${base ? "The same " : ""}${count(test.questions)} messages that decide which version is better, then the general questions.`;
  }
  if (key === "focus") return "What Claude is asked to write about.";
  if (key === "examples" && !project.writable) return "Claude writes no new ones for this use case.";
  if (key === "weights") return "Needed to look inside the model later.";
  if (key === "loops") return "After each one, Claude proposes the next. You approve each price.";
  if (key === "claude") return "It writes the examples and reads the results.";
  if (key === "patience" && settings.patience > 0) return "It ends when unseen examples stop improving, and keeps the best step.";
  if (key === "most_minutes") return "It ends in time and keeps its best step.";
  return same && base ? `The same as ${theirs}.` : "The studio's usual value.";
}

/** The form of a new version, filled in by Saphira: one value and one reason per setting, what changes first. */
export function Advised({ form, run, first }: { form: RunForm; run: AdvisedRun; first: RunStart }) {
  const benchmark = useBenchmark().data;
  const base = benchmark?.lines.find((line) => line.version !== undefined && line.version === run.follows);
  const { now, advised, set, putBack, putAllBack, words, options, before, changes } = useSettings(form, first, run, base);
  const { settings, chosen, guess, paid, project } = form;
  const own = (key: Key) => now[key] !== advised[key] && !(key === "lora_rank" && settings.method === "full");
  const used = (key: Key) => (key === "focus" ? form.examples > 0 : key === "weights" ? settings.method === "full" : key === "region" || key === "cores" || key === "memory_gb" ? paid : true);

  const why = (key: Key): React.ReactNode => {
    if (key === "lora_rank" && settings.method === "full") return "Full fine-tuning has no rank.";
    if (own(key)) {
      if (key === "learning_rate" && own("method") && settings.learning_rate === form.studio.methods.find((entry) => entry.id === settings.method)!.learning_rate) return `The usual value for ${METHOD_NAMES[settings.method as MethodId].replace(/^Full/, "full")}.`;
      if (key === "batch_size" && own("gpu") && settings.batch_size === withMachine(settings, settings.gpu, form.studio).batch_size) return usually(key, form, base, before(key) === "");
      return <>Your choice. Saphira suggested {key === "focus" ? "something else" : words(key, advised[key])}. <button type="button" className="link" onClick={() => putBack(key)}>Put it back</button></>;
    }
    const hers = key === "examples" ? run.reasons.new_examples : key in run.reasons ? run.reasons[key as keyof typeof run.reasons] : "";
    return hers || usually(key, form, base, before(key) === "");
  };
  const line = (key: Key) => (
    <tr key={key} data-own={own(key)}>
      <th scope="row">{LABELS[key]}</th>
      <td>{key === "lora_rank" && settings.method === "full" ? <span className="quiet">Not used</span> : key === "focus" ? <LongField aria-label={LABELS.focus} value={form.focus} maxLength={MOST_FOCUS} placeholder="Varied topics" onChange={(event) => form.setFocus(event.target.value)} /> : <Picker label={LABELS[key]} value={now[key]} onChange={(value) => set(key, value)} options={options(key)} disabled={key === "loops" && form.scored !== "tests"} />}</td>
      {base && <td className="quiet num">{before(key)}</td>}
      <td>{why(key)}</td>
    </tr>
  );
  const table = (keys: Key[], label: string, quiet?: boolean) => (
    <div className="table-box">
      <table className="table reasons" aria-label={label} data-follows={base ? true : undefined} style={{ "--follows": `"Version ${base?.version}: "` } as React.CSSProperties}>
        <colgroup><col style={{ width: 168 }} /><col style={{ width: 224 }} />{base && <col style={{ width: 168 }} />}<col /></colgroup>
        <thead className={quiet ? "sr-only" : undefined}><tr><th scope="col">Setting</th><th scope="col">This run</th>{base && <th scope="col">Version {base.version}</th>}<th scope="col">Why</th></tr></thead>
        <tbody>{keys.filter(used).map(line)}</tbody>
      </table>
    </div>
  );

  if (form.nothing) return <NothingToLearn />;
  if (!form.priced) return <Page title="Training">{form.refusal ? <Refusal>{form.refusal}</Refusal> : <Loading />}</Page>;
  const moved = (Object.keys(ASKED) as Key[]).filter((key) => own(key) && !(key === "learning_rate" && own("method")));
  const changed = [...MAIN, ...REST].filter((key) => changes(key) && used(key));
  const top = changed.length > 0 ? changed : MAIN;
  const same = changed.length > 0 ? MAIN.filter((key) => !changed.includes(key) && used(key)) : [];
  const rest = REST.filter((key) => !changed.includes(key) && used(key));
  const fell = base?.lost;
  const lost = benchmark?.lost_with[settings.method];
  const asks = run.asks && moved.length === 0;
  return (
    <Page title="Training" actions={<Button kind="main" onClick={form.start} disabled={form.off}>{form.action}</Button>}>
      <Answer title={asks ? run.asks : `A new version of ${chosen.name}`}>
        About {minutes(guess.expected_seconds)} of training, {paid ? `about ${usd(guess.expected_usd)}` : "free"}. {run.asks && moved.length > 0 && `It no longer answers Saphira's question: you changed ${listed(moved.map((key) => ASKED[key]!))}. `}{fell && `Version ${base!.version} ${fell.said}. `}{lost && !(fell && lost.startsWith(`Version ${base!.version} `)) && `${lost} `}Nothing is trained before you approve the price.{form.claudeSaid && ` ${form.claudeSaid}`}
      </Answer>
      {form.refusal && <Refusal calm={form.refusal === form.studio.training_off}>{form.refusal}</Refusal>}
      {(project.judge_check || project.judge_refusal) && <JudgeNotice project={project} />}
      <section className="section filled">
        <header className="section-head"><h2><Squirrel size={18} />Filled in by Saphira</h2>{[...MAIN, ...REST].some(own) ? <button type="button" className="plain" onClick={putAllBack}>Put all of it back</button> : <ButtonLink href="/new/">Start from a blank form</ButtonLink>}</header>
        {table(top, base ? `What changes from version ${base.version}` : "Filled in by Saphira")}
        {run.notes.map((note) => <p key={note} className="note"><b>Checked by the studio.</b> {note}</p>)}
      </section>
      {same.length > 0 && <Fold title={same.some(own) ? `${upper(count(same.length))} other settings` : `${plural(same.length, "setting")} kept the same as version ${base!.version}`}>{table(same, "The other settings", true)}</Fold>}
      <Fold title={`${upper(count(rest.length))} more settings`}>{table(rest, "More settings", true)}</Fold>
      <Fold title={form.benchmarks.length > 0 ? `${plural(form.benchmarks.length, "more benchmark")} after the scores` : "Add more benchmarks"}><ChecksTable always={form.checks?.always} offered={form.offered} instead={form.checks?.instead ?? ""} value={form.benchmarks} onChange={form.setBenchmarks} /></Fold>
      <section className="section">
        <Groups>
          <MadeOf form={form} />
          <PromptsFirst project={project} model={chosen} row paid={paid} />
          <JudgeNotice project={project} row />
        </Groups>
      </section>
      <Note>Scoring comes after training, on this Mac: the price step shows the time of both.</Note>
    </Page>
  );
}
