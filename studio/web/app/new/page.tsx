"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { Answer, Button, Choice, Field, Fold, Loading, Note, Reading, Refusal, Section, Settings as SettingsGrid } from "@/components/kit";
import { MethodSettings, MethodTable, withMethod } from "@/components/method";
import { Page } from "@/components/page";
import { get, messageOf, post } from "@/lib/api";
import { count, minutes, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Estimate, Machine, Project, Settings, Studio } from "@/lib/types";

const AMOUNTS = [0, 100, 200, 500, 1000];
const SCORED = [{ value: "tests", label: "The tests" }, { value: "aside", label: "Messages kept aside only" }];

const MOST_FOCUS = 300;
const RANKS = [4, 8, 16, 32, 64];
const between = (value: string | null, low: number, high: number) => (value !== null && Number(value) >= low && Number(value) <= high ? Number(value) : null);

/** Settings that Saphira's button carries. A value out of its bounds is ignored: the page shows what it will use. */
function askedSettings({ starting_settings: usual, methods }: Studio, query: URLSearchParams): Settings {
  const rank = Number(query.get("lora_rank"));
  const method = methods.find((entry) => entry.id === query.get("method"));
  return { ...usual, ...(method && withMethod(usual, method)), epochs: between(query.get("epochs"), 1, 10) ?? usual.epochs, learning_rate: between(query.get("learning_rate"), 1e-5, 1e-3) ?? usual.learning_rate, lora_rank: RANKS.includes(rank) ? rank : usual.lora_rank };
}

function NewRun({ studio, project }: { studio: Studio; project: Project }) {
  const router = useRouter();
  const query = useSearchParams();
  const [model, setModel] = useState(() => studio.models.find((entry) => entry.id === query.get("model"))?.id ?? studio.default_model);
  const [settings, setSettings] = useState<Settings>(() => {
    const asked = askedSettings(studio, query);
    const here = studio.gpus.find((machine) => machine.place === "mac")!;
    return project.stays_here && asked.gpu !== here.id ? { ...asked, gpu: here.id, batch_size: here.batch_size } : asked;
  });
  const [focus, setFocus] = useState((query.get("focus") ?? "").slice(0, MOST_FOCUS));
  const [scored, setScored] = useState("tests");
  const [weights, setWeights] = useState("deleted");
  const { writer } = studio;
  const { off } = useStudio();
  const waiting = project.waiting[writer];
  const approved = project.approved[writer] + waiting;
  const [examples, setExamples] = useState(() => {
    const asked = query.has("examples") ? Number(query.get("examples")) : NaN;
    if (project.stays_here) return 0;
    const usable = Number.isInteger(asked) && asked <= studio.limits.max_new_examples && (asked > 0 || (asked === 0 && approved > 0));
    return usable ? asked : approved > 0 ? 0 : project.default_examples;
  });
  const [wanted, setLoops] = useState(1);
  const loops = scored === "tests" ? wanted : 1;
  const [claude, setClaude] = useState(studio.claude_models[0]!);
  const [ceiling, setCeiling] = useState<number | null>(null);
  const [refusal, setRefusal] = useState("");
  const [estimates, setEstimates] = useState<Record<string, Estimate[]>>({});
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);

  useEffect(() => {
    let current = true;
    setCeiling(null);
    const wantedCost = new URLSearchParams({ project: project.id, new_examples: String(examples), max_loops: String(loops), writer, writer_model: claude, pilot_model: claude });
    get<{ claude_ceiling_usd: number; refusal: string; estimates: Record<string, Estimate[]> }>(`/ceiling?${wantedCost}`)
      .then((answer) => {
        if (!current) return;
        setCeiling(answer.claude_ceiling_usd);
        setRefusal(answer.refusal);
        setEstimates(answer.estimates);
      })
      .catch((problem) => current && setError(messageOf(problem)));
    return () => { current = false; };
  }, [project.id, examples, loops, writer, claude]);

  const start = async () => {
    setStarting(true);
    setError("");
    try {
      const { id } = await post<{ id: string }>("/pipelines", {
        project: project.id, model, writer, settings, score_tests: scored === "tests", keep_weights: settings.method === "full" && weights === "kept", new_examples: examples, focus: examples > 0 ? focus.trim() : "", max_loops: loops, writer_model: claude, pilot_model: claude, claude_ceiling_usd: ceiling,
      });
      router.push(`/run/?id=${id}`);
    } catch (problem) {
      setError(messageOf(problem));
      setStarting(false);
    }
  };

  const chosen = studio.models.find((entry) => entry.id === model)!;
  const method = studio.methods.find((entry) => entry.id === settings.method)!;
  const here = (estimates[model] ?? chosen.estimates).filter((one) => one.gpu === settings.gpu);
  const guess = here.find((one) => one.method === settings.method)!;
  const paid = settings.gpu !== "mac";
  const machines = studio.gpus.filter((machine) => !project.stays_here || machine.place === "mac");
  const amounts = project.stays_here ? [0] : [...new Set([...AMOUNTS, examples])].filter((amount) => amount <= studio.limits.max_new_examples && (amount > 0 || approved > 0)).sort((a, b) => a - b);
  const data = examples === 0 ? `the ${count(approved)} examples you have` : approved > 0 ? `the ${count(approved)} examples you have and ${count(examples)} new ones` : `${count(examples)} examples written by ${writer === "claude" ? "Claude" : "the simulation"}`;
  return (
    <Page title="Training" actions={<Button kind="main" onClick={() => void start()} disabled={starting || off || ceiling === null || Boolean(refusal)}>{starting ? "Starting…" : examples === 0 ? "Continue to the price" : "Write the examples"}</Button>}>
      <Answer title={`About ${minutes(guess.expected_seconds)} of training, ${paid ? `about ${usd(guess.expected_usd)}` : "free"}`}>
        A new version of {chosen.name}, from {data}. You approve {(examples > 0 || waiting > 0) && "the examples, then "}the price, before anything is trained. {writer === "claude" && `Claude can use up to ${ceiling === null ? "…" : usd(ceiling)} of your plan.`}
      </Answer>
      {(error || refusal) && <Refusal>{error || refusal}</Refusal>}
      <Section title="What to train">
        <SettingsGrid>
          <Choice label="Model" value={model} onChange={setModel} options={studio.models.map((entry) => ({ value: entry.id, label: `${entry.name}${entry.tried ? "" : ", not tried here yet"}` }))} />
          <Choice label="New examples" value={String(examples)} onChange={(value) => setExamples(Number(value))} options={amounts.map((amount) => ({ value: String(amount), label: amount === 0 ? `None, use the ${count(approved)} you have` : count(amount) }))} />
          <Choice label="Train on" value={settings.gpu} onChange={(value) => setSettings({ ...settings, gpu: value as Machine, batch_size: studio.gpus.find((machine) => machine.id === value)!.batch_size })} options={machines.map((machine) => ({ value: machine.id, label: machine.name }))} />
        </SettingsGrid>
        {examples > 0 && <Reading><Field label="What the new examples should cover" placeholder="Varied topics" value={focus} maxLength={MOST_FOCUS} onChange={(event) => setFocus(event.target.value)} /></Reading>}
        <Note>{chosen.licence}: {chosen.licence_note}. Scoring comes after training, on this Mac: the price step shows the time of both.{project.stays_here && " These examples come from your traces: they stay on this Mac, so it trains here and Claude writes no new ones."}</Note>
      </Section>
      <Section title="Method">
        <MethodTable methods={studio.methods} estimates={here} paid={paid} value={settings.method} onChange={(next) => setSettings(withMethod(settings, next))} />
      </Section>
      <Fold title="Advanced">
        <MethodSettings method={method} value={settings} onChange={setSettings} />
        <SettingsGrid>
          <Choice label="Score it on" help="Compare methods on the messages kept aside, then show the tests to the best one only." value={scored} onChange={setScored} options={SCORED} />
          {settings.method === "full" && <Choice label="Trained weights" help="Needed to look inside the model later. An add-on is always kept, because it is small." value={weights} onChange={setWeights} options={[{ value: "deleted", label: "Delete after the export" }, { value: "kept", label: `Keep, ${chosen.download_gb.toFixed(1)} GB more` }]} />}
          <Choice label="Versions, at most" help="After each one, Claude proposes the next. You approve each price." value={String(loops)} disabled={scored !== "tests"} onChange={(value) => setLoops(Number(value))} options={Array.from({ length: studio.limits.max_loops }, (_, index) => ({ value: String(index + 1), label: String(index + 1) }))} />
          {writer === "claude" && <Choice label="Claude model" help="It writes the examples and reads the results." value={claude} onChange={setClaude} options={studio.claude_models.map((name) => ({ value: name, label: name }))} />}
        </SettingsGrid>
      </Fold>
    </Page>
  );
}

export default function NewPage() {
  const { studio, project, error } = useStudio();
  return <Suspense>{studio && project ? <NewRun studio={studio} project={project} /> : <Page title="Training">{!error && <Loading />}</Page>}</Suspense>;
}
