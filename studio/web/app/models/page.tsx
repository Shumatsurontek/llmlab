"use client";

import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { Chat } from "@/components/chat";
import { Answer, Bar, Button, ButtonLink, Cell, Confirm, Empty, Facts, Fold, Loading, Note, Notice, OutLink, PickCell, Picker, Row, Table } from "@/components/kit";
import { LossChart, markOf } from "@/components/loss-chart";
import { ModelPlaces } from "@/components/model-places";
import { Page } from "@/components/page";
import { Thumb } from "@/components/painting";
import { messageOf, post, remove } from "@/lib/api";
import { type Curve, curveOf, loadMetrics } from "@/lib/curves";
import { count, date, day, lower, METHOD_NAMES, perAnswer, percent, plural, SETTING_LABELS, settingValue, shortModel, size, usd } from "@/lib/format";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import type { Benchmark, Scoring, Settings, Version } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

const EMPTY: Curve = curveOf([]);
const WAITS: Record<Scoring, string> = { scoring: "Being scored", "scored aside": "Not tested", "not scored": "Not scored", scored: "–" };
const nameOf = (version: Version) => `Version ${version.version}`;
const costOf = (version: Version) => `${version.machine}, ${version.gpu_usd > 0 ? usd(version.gpu_usd) : "free"}`;
const time = (seconds: number) => `${Math.floor(seconds / 60)}m ${String(Math.round(seconds % 60)).padStart(2, "0")}s`;

/** Validation loss of the chosen versions on one axis. Each kept step is the one in the file. */
function Curves({ versions }: { versions: Version[] }) {
  const [found, setFound] = useState<Record<string, Curve>>({});
  const [error, setError] = useState("");
  const wanted = versions.map((version) => version.train_job).join();
  useEffect(() => {
    let current = true;
    Promise.all(versions.map(async (version) => [version.train_job, curveOf(await loadMetrics(version.pipeline_id, version.loop))] as const))
      .then((all) => current && setFound(Object.fromEntries(all)))
      .catch((problem) => current && setError(messageOf(problem)));
    return () => { current = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wanted]);
  if (error) return <Notice tone="error">{error}</Notice>;
  const first = versions[0]!;
  return (
    <LossChart
      series={versions.map((version, index) => ({ name: nameOf(version), own: index === 0, curve: found[version.train_job] ?? EMPTY }))}
      total={Math.max(...versions.map((version) => version.steps))} free
      mark={versions.length === 1 ? markOf(found[first.train_job] ?? EMPTY, first.kept_step) : undefined}
      label={versions.map((version) => `${nameOf(version)}: validation loss ${version.validation_loss.toFixed(2)} at step ${version.kept_step}`).join(". ") + "."}
    />
  );
}

function Trained({ version, rival, versions, onRival }: { version: Version; rival: Version | undefined; versions: Version[]; onRival: (value: string) => void }) {
  const shown = rival ? [version, rival] : [version];
  const settings = (Object.keys(SETTING_LABELS) as (keyof Settings)[]).filter((key) => key !== "gpu");
  const lines: [string, (entry: Version) => string][] = [
    ["Examples", (entry) => `${count(entry.data.train)}, and ${count(entry.data.validation)} kept aside`],
    ["Approved by a person", (entry) => (entry.data.approved_by_person === 0 ? "None, checked automatically" : count(entry.data.approved_by_person))],
    ["Validation loss", (entry) => `${entry.validation_loss.toFixed(2)} at step ${count(entry.kept_step)}`],
    ...settings.map((key): [string, (entry: Version) => string] => [SETTING_LABELS[key], (entry) => settingValue(entry.settings[key])]),
    ["System prompt in the file", (entry) => (entry.on_this_mac ? entry.prompt_in_file ?? "None" : "–")],
    ["Machine", costOf], ["Claude", (entry) => (entry.claude_usd > 0 ? `${usd(entry.claude_usd)} of your plan` : "Not used")],
  ];
  return (
    <Fold title={rival ? `${nameOf(version)} next to ${lower(nameOf(rival))}` : `How ${lower(nameOf(version))} was trained`} open={Boolean(rival)}>
      {versions.length > 1 && <Bar><Picker label="Next to" value={rival ? String(rival.version) : ""} onChange={onRival} options={[{ value: "", label: "Compare with…" }, ...versions.filter((entry) => entry !== version).map((entry) => ({ value: String(entry.version), label: nameOf(entry) }))]} /></Bar>}
      {rival ? (
        <Table label="Two versions" least={0} columns={[{ label: "" }, ...shown.map((entry) => ({ label: nameOf(entry), width: "34%" }))]}>
          {lines.map(([name, value]) => {
            const same = value(shown[0]!) === value(shown[1]!);
            return <Row key={name}><Cell tone="quiet">{name}</Cell>{shown.map((entry) => <Cell key={entry.version} tone={same ? "quiet" : undefined} tip={value(entry)}>{value(entry)}</Cell>)}</Row>;
          })}
        </Table>
      ) : <Facts items={lines.map(([name, value]) => [name, value(version)])} />}
      <Curves versions={shown} />
      <Note><OutLink href={`/run/?id=${version.pipeline_id}&loop=${version.loop}&step=train`}>Open the run</OutLink></Note>
    </Fold>
  );
}

function Versions({ versions, asked, benchmark, reload }: { asked: number; versions: Version[]; benchmark: Benchmark | null; reload: () => Promise<void> }) {
  const [chosen, setChosen] = useState(asked);
  useEffect(() => setChosen(asked), [asked]);
  const [beside, setBeside] = useState("");
  const [error, setError] = useState("");
  const [writing, setWriting] = useState(false);
  const version = versions.find((entry) => entry.version === chosen) ?? versions[0]!;
  const rival = versions.find((entry) => String(entry.version) === beside && entry !== version);
  const lineOf = (entry: Version) => benchmark?.lines.find((line) => line.train_job === entry.train_job);
  const test = benchmark?.main_test ?? "";
  const metric = benchmark?.main_metric ?? "";
  const testName = benchmark?.tests.find((entry) => entry.id === test)?.name ?? "";
  const originalsOf = (model: string) => {
    const own = benchmark?.lines.filter((line) => line.model === model && line.kind !== "trained" && line.kind !== "reference") ?? [];
    const score = (line: Benchmark["lines"][number]) => line.tests[test]?.metrics[metric] ?? -1;
    const [best] = own.toSorted((a, b) => score(b) - score(a));
    const prompt = own.find((line) => line.kind === "prompt");
    return [{ model, line: prompt, note: "the original, prompt only" }, ...(best && best !== prompt ? [{ model, line: best, note: "the original, best prompt" }] : [])];
  };
  const originals = [...new Set(versions.map((entry) => entry.model))].flatMap(originalsOf);
  const erase = async () => {
    setError("");
    try {
      await remove(`/pipelines/${version.pipeline_id}/loops/${version.loop}/model`);
      await reload();
    } catch (problem) {
      setError(messageOf(problem));
    }
  };
  const addPrompt = async () => {
    setError("");
    setWriting(true);
    try {
      await post(`/pipelines/${version.pipeline_id}/loops/${version.loop}/model/prompt`, {});
      await reload();
    } catch (problem) {
      setError(messageOf(problem));
    }
    setWriting(false);
  };
  const timesOf = (entry: Version) => {
    const questions = benchmark?.tests.find((one) => one.id === test)?.questions;
    const original = benchmark?.lines.find((line) => line.model === entry.model && line.kind === "original")?.tests[test];
    const own = lineOf(entry)?.tests[test];
    return own && original && questions ? `On the ${lower(testName)}, ${lower(nameOf(entry))} takes ${perAnswer(own.seconds, questions)} per answer and the original ${perAnswer(original.seconds, questions)}.` : "";
  };
  const actions = version.on_this_mac && (
    <>
      <Confirm title={`Delete the file of ${lower(nameOf(version))}?`} action="Delete" keep="Keep it" danger onConfirm={() => void erase()} trigger={<Button>Delete the file</Button>}>
        This frees {size((version.bytes ?? 0) + version.weights_bytes)}{version.weights_bytes > 0 && ", with the trained weights kept to look inside it"}. Its scores and answers stay. You would have to train again to get the file back.
      </Confirm>
      <Button kind="main" asChild><a href={`/api/pipelines/${version.pipeline_id}/loops/${version.loop}/model.gguf`} download>Save a copy</a></Button>
    </>
  );
  return (
    <Page title="Models" tabs={<ModelPlaces open="try" version={version.version} />} actions={actions}>
      {error && <Notice tone="error">{error}</Notice>}
      <Answer title={version.on_this_mac ? `${nameOf(version)} is ready on this Mac` : `The file of ${lower(nameOf(version))} is not on this Mac`}>
        {version.on_this_mac ? `One GGUF file of ${size(version.bytes ?? 0)}. It works offline.${version.prompt_in_file ? " It carries its system prompt, so it also answers as trained in other apps that use the chat template of the file." : ""}` : "Its scores, answers and settings are kept. Train again to get a file."}
      </Answer>
      {version.file_problem && <Notice tone="error">The file of {lower(nameOf(version))} is damaged: {version.file_problem}. Its scores and answers are kept.</Notice>}
      {version.on_this_mac && !version.prompt_in_file && !version.file_problem && (
        <Notice tone="waits" action={(
          <Confirm title={`Add the system prompt to the file of ${lower(nameOf(version))}?`} action="Add it" keep="Leave the file as it is" onConfirm={() => void addPrompt()} trigger={<Button disabled={writing}>{writing ? "Writing the file" : "Add it to the file"}</Button>}>
            The studio writes the file again, with the same weights, and it replaces the current one. Its scores don&apos;t change. Copies that you saved before stay without the prompt.
          </Confirm>
        )}>
          This file has no system prompt. In another app, the model can answer in words, even if you type the prompt there.
        </Notice>
      )}
      <Table label="Models" pick tall top least={760} columns={[{ label: "Model" }, { label: testName || "Score", width: 120, end: true }, { label: "Step kept", width: 150, end: true }, { label: "Training time", width: 132, end: true }, { label: "File", width: 88, end: true }, { label: "Made", width: 88, end: true }]}>
        {versions.map((entry) => {
          const score = lineOf(entry)?.tests[test]?.metrics[metric];
          return (
            <Row key={entry.version} selected={entry === version}>
              <PickCell strong={entry === version} note={`${METHOD_NAMES[entry.settings.method]}, ${plural(entry.data.train, "example")}`} onPick={() => { setChosen(entry.version); setBeside(""); }}><Thumb version={{ ...entry }} />{nameOf(entry)}</PickCell>
              {score === undefined ? <Cell end tone="quiet">{WAITS[entry.state]}</Cell> : <Cell end num tip={testName} always>{percent(score)}</Cell>}
              <Cell end num>{count(entry.kept_step)} of {count(entry.steps)}</Cell>
              <Cell end num>{time(entry.training_seconds)}</Cell>
              <Cell end num>{entry.on_this_mac ? size(entry.bytes ?? 0) : "Deleted"}</Cell>
              <Cell end num tip={day(entry.trained_at)} always>{date(entry.trained_at)}</Cell>
            </Row>
          );
        })}
        {originals.map(({ model, line, note }) => {
          const score = line?.tests[test]?.metrics[metric];
          return (
            <Row key={`${model} ${note}`} aside>
              <PickCell note={note}>{shortModel(model)}</PickCell>
              <Cell end num tone="quiet" tip={line ? `${testName}, ${lower(line.label)}` : testName} always={score !== undefined}>{score === undefined ? "–" : percent(score)}</Cell>
              <Cell end tone="quiet">–</Cell><Cell end tone="quiet">–</Cell><Cell end num tone="quiet">{line?.bytes ? size(line.bytes) : "–"}</Cell><Cell end tone="quiet">–</Cell>
            </Row>
          );
        })}
      </Table>
      {version.on_this_mac && !version.file_problem && <Chat key={`chat ${version.train_job}`} id={version.pipeline_id} loop={version.loop} name={nameOf(version)} best={lineOf(version)?.verdicts[test]?.best} note={timesOf(version)} />}
      <Trained key={`trained ${version.train_job} ${beside}`} version={version} rival={rival} versions={versions} onRival={setBeside} />
    </Page>
  );
}

function FromQuery() {
  const asked = Number(useSearchParams().get("version"));
  const project = useStudio().project?.id;
  const models = useLoaded<{ models: Version[] }>(project ? `/projects/${project}/models` : "");
  const benchmark = useBenchmark();
  const error = models.error || benchmark.error;
  if (!models.data || (!benchmark.data && !error)) return <Page title="Models">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  if (models.data.models.length === 0) return <Page title="Models"><Empty title="No model yet" action={<ButtonLink kind="main" href="/training/">Go to training</ButtonLink>}>Each version you train appears here, as a file you can keep.</Empty></Page>;
  const all = models.data.models;
  const first = all.find((entry) => entry.on_this_mac) ?? all[0]!;
  return <Versions versions={all} asked={all.some((entry) => entry.version === asked) ? asked : first.version} benchmark={benchmark.data} reload={models.reload} />;
}

export default function ModelsPage() {
  return <Suspense><FromQuery /></Suspense>;
}
