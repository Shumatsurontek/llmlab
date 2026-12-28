"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { Advised } from "@/components/advised";
import { JudgeNotice } from "@/components/judge-notice";
import { ChecksTable } from "@/components/checks";
import { FirstExamples } from "@/components/first-examples";
import { Answer, Aside, Button, ButtonLink, Choice, Empty, Field, Group, Groups, Loading, Note, Notice, Paragraph, PlainButton, Reading, Refusal, Section, Settings as SettingsGrid, Switch } from "@/components/kit";
import { CardTable, CHOICES, LEARNING, MethodTable, PatienceTable, patienceSaid, Pickers, RENTED, type Tuned } from "@/components/method";
import { NothingToLearn } from "@/components/nothing-to-learn";
import { MadeOf } from "@/components/made-of";
import { Page } from "@/components/page";
import { PromptsFirst } from "@/components/prompts-first";
import { FillIn, nameOf as claudeName } from "@/components/saphira";
import { count, KEEP_LABELS, limitOf, lower, minutes, plural, settingValue, usd } from "@/lib/format";
import { inWords } from "@/lib/side";
import { AUTOMATIC, MOST_FOCUS, pickOf, type RunForm, useRunForm, withMachine, withMethod, type RunStart } from "@/lib/run-form";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { AdvisedRun, Project, Settings, Studio } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const SCORED = [{ value: "tests", label: "The tests" }, { value: "aside", label: "Messages kept aside only" }];
const RANKS = [4, 8, 16, 32, 64];
const between = (value: string | null, low: number, high: number) => (value !== null && Number(value) >= low && Number(value) <= high ? Number(value) : null);

/** What the address carries, from a page of the studio. A value out of its bounds is ignored: the page shows what it will use. */
function fromAddress({ starting_settings: usual, methods, models, default_model }: Studio, query: URLSearchParams): RunStart {
  const rank = Number(query.get("lora_rank"));
  const method = methods.find((entry) => entry.id === query.get("method"));
  const settings: Settings = { ...usual, ...(method && withMethod(usual, method)), epochs: between(query.get("epochs"), 1, 10) ?? usual.epochs, learning_rate: between(query.get("learning_rate"), 1e-5, 1e-3) ?? usual.learning_rate, lora_rank: RANKS.includes(rank) ? rank : usual.lora_rank };
  return { settings, model: models.find((entry) => entry.id === query.get("model"))?.id ?? default_model, examples: query.has("examples") ? Number(query.get("examples")) : null, focus: query.get("focus") ?? "" };
}

/** The settings of a run, closed: each line says its value in words, so a newcomer opens none of them. */
function RunSettings({ form }: { form: RunForm }) {
  const { studio, settings, setSettings, chosen, guess, scored, loops, claude, writer, project, paid, several, versions, sharedRate } = form;
  const method = studio.methods.find((entry) => entry.id === settings.method)!;
  const usual: Settings = { ...withMethod(withMachine(studio.starting_settings, paid ? AUTOMATIC : "mac", studio), method), ...(form.shortened && { epochs: settings.epochs }) };
  const differs = (keys: (keyof Settings)[]) => keys.some((key) => settings[key] !== usual[key]);
  const ends = settings.keep === "lowest_validation_loss";
  const added = form.offered.filter((check) => form.benchmarks.includes(check.id));
  const changed = {
    learning: several ? sharedRate !== null || differs(LEARNING.filter((key) => key !== "learning_rate")) : differs(LEARNING), ending: ends && differs(["patience", "checks", ...(paid ? [] : ["most_minutes" as const])]), saved: differs(["keep"]) || (method.id === "full" && form.weights === "kept"),
    machine: pickOf(settings) !== pickOf(usual) || differs(["most_minutes", ...RENTED]), checks: added.length > 0 || (!several && scored !== "tests"), next: loops > 1 || claude !== studio.claude_models[0],
  };
  const putBack = () => {
    setSettings(usual);
    form.usualPasses();
    form.setSharedRate(null);
    form.setWeights("deleted"); form.setBenchmarks([]); form.setScored("tests"); form.setLoops(1); form.setClaude(studio.claude_models[0]!);
  };
  const limit = limitOf(guess.most_seconds);
  const always = form.checks?.always ?? [];
  const own = new Set(versions.map((one) => one.learning_rate)).size > 1;
  const rate = !several ? `rate ${settingValue(settings.learning_rate)}` : own ? "the usual rate of each method" : `rate ${settingValue(versions[0]?.learning_rate ?? settings.learning_rate)}`;
  const picked = (keys: Tuned[], more?: React.ReactNode) => <Pickers keys={keys} method={method} value={settings} onChange={setSettings}>{more}</Pickers>;
  return (
    <Section title="Settings" aside={Object.entries(changed).some(([name, value]) => value && (name !== "machine" || paid)) ? <PlainButton onClick={putBack}>Back to the usual values</PlainButton> : <Aside>All on the usual values</Aside>}>
      <Groups>
        <Group title="Learning" changed={changed.learning} value={[`${plural(settings.epochs, "pass", "passes")}${form.shortened ? ` instead of ${studio.starting_settings.epochs}, to fit in ${limit}` : ""}`, rate, method.uses_rank && `rank ${settings.lora_rank}`].filter(Boolean).join(", ")}>
          {!several ? picked(LEARNING) : picked(LEARNING.filter((key) => key !== "learning_rate"), <Choice label="Learning rate" help="How far each step moves the weights." value={sharedRate === null ? "usual" : String(sharedRate)} onChange={(value) => form.setSharedRate(value === "usual" ? null : Number(value))} options={[{ value: "usual", label: "Usual for each method" }, ...CHOICES.learning_rate.map((value) => ({ value: String(value), label: settingValue(value) }))]} />)}
        </Group>
        <Group title="Stopping early" changed={changed.ending} value={!ends ? "Off, because the last step is kept" : settings.patience === 0 ? "Off, it does every step" : `After ${patienceSaid(settings.patience)}`}>
          <Paragraph>During training, it is checked on examples that it never studies. Once that error stops falling, more steps mostly make it memorize.</Paragraph>
          <PatienceTable stopping={form.stopping} value={settings.patience} disabled={!ends} onChange={(patience) => setSettings({ ...settings, patience: patience as Settings["patience"] })} />
          {picked(paid ? ["checks"] : ["checks", "most_minutes"])}
        </Group>
        <Group title="Saved steps" changed={changed.saved} value={method.id === "full" ? `${KEEP_LABELS[settings.keep]} only` : ends ? "The best one, and the last to go on from" : "The last one"}>
          <Paragraph>{method.id === "full" ? "This method changes the whole model, so only the step it uses is saved. A stopped run starts again." : `${paid ? "Each check during training is saved, so a stopped run goes on from the last one." : "The run is saved at each check and every 2 and a half minutes, so a stop loses about 3 minutes of work."} Once the run ends, only the step it uses stays.`}</Paragraph>
          <Pickers keys={["keep"]} method={method} value={settings} onChange={(next) => setSettings({ ...next, patience: next.keep === "last_step" ? 0 : usual.patience })}>
            {method.id === "full" && <Choice label="Trained weights" help="Needed to look inside the model later." value={form.weights} onChange={form.setWeights} options={[{ value: "deleted", label: "Delete after the export" }, { value: "kept", label: `Keep, ${chosen.download_gb.toFixed(1)} GB more` }]} />}
          </Pickers>
        </Group>
        {paid && (
          <Group title="Machine at Modal" changed={changed.machine} value={`${settings.auto_card ? "Automatic, one" : "One"} ${form.card.name.replace("Modal, ", "")}${several ? " for each" : ""}, for ${limit} at most${settings.region === "any" ? "" : `, in ${settings.region === "eu" ? "Europe" : "the United States"}`}`}>
            <CardTable studio={studio} estimates={form.guesses} value={settings} tried={form.tried} onChange={(pick) => setSettings(withMachine(settings, pick, studio))} />
            {picked(["most_minutes", ...RENTED])}
          </Group>
        )}
        <Group title="Benchmarks" changed={changed.checks} value={[...(several ? ["Messages kept aside", ...always.filter((check) => check.general).map((check) => check.name)] : always.map((check) => check.name)), ...added.map((check) => check.name)].map((name, index) => (index ? lower(name) : name)).join(", ")}>
          <ChecksTable always={always} offered={form.offered} instead={form.checks?.instead ?? ""} value={form.benchmarks} onChange={form.setBenchmarks} />
          {several ? <Note>The tests are for the version you keep.</Note> : <SettingsGrid><Choice label="Score it on" help="Compare methods on the messages kept aside, then show the tests to the best one only." value={scored} onChange={form.setScored} options={SCORED} /></SettingsGrid>}
        </Group>
        <Group title="Next versions" changed={changed.next} value={several ? "Off, you choose one of these first" : loops === 1 ? "This one only" : `Up to ${loops}, you approve each price`}>
          <SettingsGrid>
            <Choice label="Versions, at most" help="After each one, Claude proposes the next. You approve each price." value={String(loops)} disabled={several || scored !== "tests"} onChange={(value) => form.setLoops(Number(value))} options={Array.from({ length: studio.limits.max_loops }, (_, index) => ({ value: String(index + 1), label: String(index + 1) }))} />
            {writer === "claude" && <Choice label="Claude model" help={project.writable ? "It writes the examples and reads the results." : "It reads the results."} value={claude} onChange={form.setClaude} options={studio.claude_models.map((name) => ({ value: name, label: claudeName(name) }))} />}
          </SettingsGrid>
        </Group>
      </Groups>
    </Section>
  );
}

const methodName = (studio: Studio, id: string) => studio.methods.find((entry) => entry.id === id)!.name;

function NewRun({ studio, project }: { studio: Studio; project: Project }) {
  const query = useSearchParams();
  const form = useRunForm(studio, project, fromAddress(studio, query), !query.has("epochs"));
  const { settings, setSettings, chosen, guess, paid, waiting, ready, examples, several, versions, tooFew } = form;
  const benchmark = useBenchmark().data;
  if (form.nothing) return <NothingToLearn />;
  if (!form.priced) return <Page title="Training">{form.refusal ? <Refusal>{form.refusal}</Refusal> : <Loading />}</Page>;
  const lost = Object.values(benchmark?.lost_with ?? {});
  const known = form.tried(settings.gpu);
  const time = `About ${minutes(guess.expected_seconds)}`;
  const most = `at most ${usd(guess.worst_usd)}`;
  const total = tooFew || form.fitting ? null : !paid ? <><b>Free</b><span>{time.replace("A", "a")}</span></> : <>{known && <b>About {usd(guess.expected_usd)}</b>}<span className={form.over ? "lost" : undefined}>{known ? most : most.replace("a", "A")}{form.over && `, over the ${usd(form.left)} left`}</span></>;
  return (
    <Page title="Training" total={total} actions={<Button kind="main" onClick={form.start} disabled={form.off}>{form.action}</Button>}>
      <Answer title={form.fitting ? "Finding what fits on this Mac…" : tooFew ? "Choose what to compare" : !paid ? `${time} of training, free` : known ? `${time} of training, about ${usd(guess.expected_usd)}` : `${most.replace("a", "A")} of training`}>
        {versions.length > 1 ? `${inWords(versions.length)} versions of ${chosen.name} at the same time` : `A new version of ${chosen.name}`}, from {form.data}. {paid && `You approve ${examples > 0 || waiting > 0 ? "the examples, then " : ""}${versions.length > 1 ? "one price for all of them" : "the price"} before anything is trained. `}{form.claudeSaid}
      </Answer>
      {form.refusal && (form.wayOut ? <Notice tone="waits" action={<Button onClick={form.wayOut.take}>{form.wayOut.label}</Button>}>{form.refusal}</Notice> : <Refusal calm={form.refusal === studio.training_off}>{form.refusal}</Refusal>)}
      {(project.judge_check || project.judge_refusal) && <JudgeNotice project={project} />}
      <Section title="What to train" aside={<FillIn />}>
        <SettingsGrid>
          <Choice label="Model" value={form.model} onChange={form.setModel} options={studio.models.map((entry) => ({ value: entry.id, label: `${entry.name}${entry.tried ? "" : ", not tried here yet"}` }))} />
          {project.writable && <Choice label="New examples" value={String(examples)} onChange={(value) => form.setExamples(Number(value))} options={form.amounts.map((amount) => ({ value: String(amount), label: amount === 0 ? `None, use all ${count(ready)}` : count(amount) }))} />}
          <Choice label="Train on" value={paid ? "modal" : "mac"} onChange={(value) => setSettings(withMachine(settings, value === "mac" ? "mac" : AUTOMATIC, studio))} options={[{ value: "mac", label: "This Mac" }, ...(project.stays_here ? [] : [{ value: "modal", label: "Modal" }])]} />
        </SettingsGrid>
        {examples > 0 && <Reading><Field label="What the new examples should cover" placeholder="Varied topics" value={form.focus} maxLength={MOST_FOCUS} onChange={(event) => form.setFocus(event.target.value)} /></Reading>}
        {project.stays_here ? <Note>These examples come from your own files: they stay on this Mac, so it trains here and Claude writes no new ones.</Note> : null}
        <Groups>
          <Group title="Method" changed={several || settings.method !== studio.starting_settings.method} value={several ? versions.map((one) => methodName(studio, one.method)).join(", ") : `${methodName(studio, settings.method)}${settings.method === studio.starting_settings.method ? ", the usual one" : ""}`}>
            {!project.stays_here && paid && <Switch label="Versions at the same time" value={several ? "several" : "one"} onChange={(value) => { if ((value === "several") !== several) form.compare(value === "several"); }} options={[{ value: "one", label: "One version" }, { value: "several", label: "Side by side" }]} />}
            <MethodTable methods={studio.methods} usual={studio.starting_settings.method} estimates={form.here} paid={paid} tried={known} value={settings.method} several={several ? { picked: versions.map((one) => one.method), most: studio.limits.side_by_side, onTick: form.tick } : undefined} onChange={(next) => setSettings(withMethod(settings, next))} />
            {several && <Note>{tooFew ? "Choose one or two more." : `Same model, examples, settings and seed: only the method changes.${versions.length < studio.limits.side_by_side ? " You can add one more." : ""}`}</Note>}
            {lost.length > 0 && <Note>{lost.join(" ")}</Note>}
          </Group>
          <MadeOf form={form} />
          <PromptsFirst project={project} model={chosen} row paid={paid} />
          <JudgeNotice project={project} row />
        </Groups>
      </Section>
      <RunSettings form={form} />
    </Page>
  );
}

/** Saphira kept the values and the reasons with her answer: the address only names it. */
function FilledIn({ studio, project, answer }: { studio: Studio; project: Project; answer: string }) {
  const { data: run, error } = useLoaded<AdvisedRun>(`/projects/${project.id}/advice/${encodeURIComponent(answer)}`);
  const scores = useBenchmark();
  if (error) return <Page title="Training"><Empty title="This filled-in run can't be opened" action={<ButtonLink kind="main" href="/new/">Start from a blank form</ButtonLink>}>{error}</Empty></Page>;
  if (!run || (!scores.data && !scores.error)) return <Page title="Training"><Loading /></Page>;
  return <Opened studio={studio} project={project} run={run} />;
}
function Opened({ studio, project, run }: { studio: Studio; project: Project; run: AdvisedRun }) {
  const first: RunStart = { model: run.model, examples: run.new_examples, focus: run.focus, settings: { ...studio.starting_settings, method: run.method, epochs: run.epochs, learning_rate: run.learning_rate, lora_rank: run.lora_rank } };
  const form = useRunForm(studio, project, first);
  return <Advised form={form} run={run} first={first} />;
}

function Form() {
  const { studio, project, error } = useStudio();
  const answer = useSearchParams().get("advice");
  if (!studio || !project) return <Page title="Training">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  if (project.starters > 0 && !project.writable && project.approved[studio.writer] + project.waiting[studio.writer] === 0) return <Page title="Training"><FirstExamples project={project} /></Page>;
  const key = `${project.id} ${answer ?? ""}`;
  return answer ? <FilledIn key={key} studio={studio} project={project} answer={answer} /> : <NewRun key={key} studio={studio} project={project} />;
}

export default function NewPage() {
  return <Suspense><Form /></Suspense>;
}
