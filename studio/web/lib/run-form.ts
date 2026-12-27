"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { get, messageOf, post } from "./api";
import { count, usd } from "./format";
import { useStudio } from "./studio-context";
import type { Forecast, Machine, Method, Project, Settings, Studio } from "./types";

const AMOUNTS = [0, 100, 200, 500, 1000];
export const MOST_FOCUS = 300;
/** The settings after a change of method: each one starts from its own learning rate. */
export const withMethod = (settings: Settings, method: Method): Settings => ({ ...settings, method: method.id, learning_rate: method.learning_rate });
/** The settings after a change of machine: each one has its usual batch size. */
export const withMachine = (settings: Settings, gpu: Machine, studio: Studio): Settings => ({ ...settings, gpu, batch_size: studio.gpus.find((machine) => machine.id === gpu)!.batch_size });

/** What a run starts from. `examples` is empty when nobody asked for an amount. */
export type RunStart = { model: string; settings: Settings; examples: number | null; focus: string };
export type RunForm = ReturnType<typeof useRunForm>;

/** Everything a new version needs before its price: the plain form and the one that Saphira filled in share it. */
export function useRunForm(studio: Studio, project: Project, first: RunStart) {
  const router = useRouter();
  const { off } = useStudio();
  const { writer } = studio;
  const waiting = project.waiting[writer];
  const ready = project.approved[writer] + waiting;
  const [model, setModel] = useState(first.model);
  const [settings, setSettings] = useState<Settings>(() => (project.stays_here && first.settings.gpu !== "mac" ? withMachine(first.settings, "mac", studio) : first.settings));
  const [focus, setFocus] = useState(first.focus.slice(0, MOST_FOCUS));
  const [scored, setScored] = useState("tests");
  const [weights, setWeights] = useState("deleted");
  const [examples, setExamples] = useState(() => {
    const asked = first.examples;
    if (!project.writable) return 0;
    const usable = asked !== null && Number.isInteger(asked) && asked <= studio.limits.max_new_examples && (asked > 0 || (asked === 0 && ready > 0));
    return usable ? asked : ready > 0 ? 0 : project.default_examples;
  });
  const [wanted, setLoops] = useState(1);
  const loops = scored === "tests" ? wanted : 1;
  const [claude, setClaude] = useState(studio.claude_models[0]!);
  const [benchmarks, setBenchmarks] = useState<string[]>([]);
  const [told, setTold] = useState<(Forecast & { asked: string }) | null>(null);
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);

  const asked = new URLSearchParams({ project: project.id, new_examples: String(examples), max_loops: String(loops), writer, writer_model: claude, pilot_model: claude }).toString();
  const chosenSettings = new URLSearchParams(Object.entries(settings).map(([key, value]) => [key, String(value)])).toString();
  useEffect(() => {
    let current = true;
    get<Forecast>(`/ceiling?${asked}&${chosenSettings}`)
      .then((answer) => { if (current) setTold({ ...answer, asked }); })
      .catch((problem) => current && setError(messageOf(problem)));
    return () => { current = false; };
  }, [asked, chosenSettings]);
  const ceiling = told?.asked === asked ? told.claude_ceiling_usd : null;

  const uses = told?.asked === asked ? told.claude_uses : null;
  /** What Claude may do in this run and the most it can cost, for the page to say before the click. */
  const claudeSaid = (): string => {
    if (writer !== "claude" || !uses || ceiling === 0) return "";
    if (examples > 0 || waiting > 0 || loops > 1) return `Claude can use up to ${usd(ceiling!)} of your plan: ${[uses.writing > 0 && `${usd(uses.writing)} to write`, `${usd(uses.checking)} to check examples`, `${usd(uses.proposing)} to propose what comes next`].filter(Boolean).join(", ")}.`;
    return `After the scores, Claude proposes the next version, for ${usd(uses.proposing)} of your plan at most. It uses ${usd(uses.checking)} more only if you import examples during the run.`;
  };

  const start = async () => {
    setStarting(true);
    setError("");
    try {
      const { id } = await post<{ id: string }>("/pipelines", {
        project: project.id, model, writer, settings, score_tests: scored === "tests", keep_weights: settings.method === "full" && weights === "kept", benchmarks, new_examples: examples, focus: examples > 0 ? focus.trim() : "", max_loops: loops, writer_model: claude, pilot_model: claude, claude_ceiling_usd: ceiling,
      });
      router.push(`/run/?id=${id}`);
    } catch (problem) {
      setError(messageOf(problem));
      setStarting(false);
    }
  };

  const chosen = studio.models.find((entry) => entry.id === model)!;
  const guesses = told?.estimates[model] ?? chosen.estimates;
  const card = studio.gpus.find((machine) => machine.id === settings.gpu)!;
  const tried = (id: string) => studio.gpus.some((machine) => machine.id === id && machine.tried) || Object.values(told?.estimates ?? {}).flat().some((one) => one.gpu === id && one.measured);
  const guessOn = (gpu: Machine) => guesses.find((one) => one.gpu === gpu && one.method === settings.method)!;
  const amounts = !project.writable ? [0] : [...new Set([...AMOUNTS, examples])].filter((amount) => amount <= studio.limits.max_new_examples && (amount > 0 || ready > 0)).sort((a, b) => a - b);
  const left = studio.budget.limit_usd - studio.budget.spent_usd - studio.budget.held_usd;
  const most = guessOn(settings.gpu).worst_usd;
  const over = most > left ? `This could cost ${usd(most)}. You have ${usd(left)} left for Modal: choose a smaller machine or a shorter limit.` : "";
  return {
    studio, project, chosen, writer, waiting, ready, amounts,
    model, setModel, settings, setSettings, focus, setFocus, scored, setScored, weights, setWeights, examples, setExamples, loops, setLoops, claude, setClaude,
    priced: told !== null, benchmarks, setBenchmarks, checks: told?.checks, offered: told?.checks.offered[model] ?? [], stopping: told?.stopping, card, tried, left, over,
    claudeSaid: claudeSaid(), refusal: error || over || (told?.refusal ?? ""), off: starting || off || ceiling === null || Boolean(over || told?.refusal), start: () => void start(),
    action: starting ? "Starting…" : examples === 0 ? (settings.gpu === "mac" ? "Continue" : "Continue to the price") : "Write the examples",
    guesses, here: guesses.filter((one) => one.gpu === settings.gpu), guess: guessOn(settings.gpu), guessOn, paid: settings.gpu !== "mac",
    machines: studio.gpus.filter((machine) => !project.stays_here || machine.place === "mac"),
    data: examples === 0 ? `the ${count(ready)} examples you have` : ready > 0 ? `the ${count(ready)} examples you have and ${count(examples)} new ones` : `${count(examples)} examples written by ${writer === "claude" ? "Claude" : "the simulation"}`,
  };
}
