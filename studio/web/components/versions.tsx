"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import { Answer, Aside, Axis, Bar, Button, ButtonLink, Cell, Empty, Fold, Loading, Note, Notice, OutLink, Paragraph, PickCell, Picker, Plot, Refusal, Row, Section, Table } from "@/components/kit";
import { messageOf, post } from "@/lib/api";
import { lower, memory, METHOD_NAMES, minutes, modelName, percent, plural, settingValue, signed, spans, usd } from "@/lib/format";
import type { MeasuredVersion, MethodScore, Setting, Settings, Versions as Measured, Versus } from "@/lib/types";
import { asideHref } from "@/lib/setups";
import { useStudio } from "@/lib/studio-context";
import { useLoaded } from "@/lib/use-loaded";
import { useNarrow } from "@/lib/use-narrow";
import { listed } from "@/lib/side";
import { helpOf, lossesOf, withLoss } from "@/lib/verdict";

export const ASIDE = "aside";
type Tuned = Exclude<Setting, "gpu" | "method">;
type Tested = Pick<MeasuredVersion, "settings">;
const SAID: Record<Tuned, (version: Tested) => string> = {
  learning_rate: ({ settings }) => `rate ${settingValue(settings.learning_rate)}`,
  lora_rank: ({ settings }) => (settings.method === "full" ? "" : `rank ${settings.lora_rank}`),
  epochs: ({ settings }) => plural(settings.epochs, "pass", "passes"),
  batch_size: ({ settings }) => `batch ${settings.batch_size}`,
  noise: ({ settings }) => (settings.noise === 0 ? "no noise" : `noise ${settings.noise}`),
  seed: ({ settings }) => `seed ${settings.seed}`,
  keep: ({ settings }) => (settings.keep === "last_step" ? "last step" : "lowest loss"),
  patience: ({ settings }) => (settings.patience === 0 ? "no early stop" : `early stop ${settings.patience}`),
  checks: ({ settings }) => `${settings.checks} checks during training`,
  region: () => "",
  cores: () => "",
  memory_gb: () => "",
  most_minutes: ({ settings }) => (settings.most_minutes === 0 ? "" : `${settings.most_minutes} min limit`),
};
const LEAST = 1000;
const SCORE = 2;

/** On a phone the score comes second, so that it shows without scrolling. */
const scoreSecond = <T,>(narrow: boolean, items: T[]): T[] => (narrow ? [items[0]!, items[SCORE]!, ...items.filter((_, index) => index !== 0 && index !== SCORE)] : items);

const memoryOf = (version: MeasuredVersion) => (version.peak_memory_gb === null ? undefined : `${memory(version.peak_memory_gb)} of memory`);
const nameOf = (version: MeasuredVersion) => `Version ${version.version}`;
const gapOf = (versus: Versus) => (!versus.certain && Math.round(versus.gain * 100) === 0 ? "Same score" : versus.certain ? `${signed(versus.gain)}, likely ${signed(versus.low)} to ${signed(versus.high)}` : `${signed(versus.gain)}, could be chance`);

/** What sets each version apart: the settings that are not those of most versions. */
function differences(versions: Tested[], keys = Object.keys(SAID) as Tuned[]): (version: Tested) => string {
  const usual = Object.fromEntries(keys.map((key) => {
    const seen = new Map<Settings[Tuned], number>();
    for (const { settings } of versions) seen.set(settings[key], (seen.get(settings[key]) ?? 0) + 1);
    return [key, [...seen].sort((a, b) => b[1] - a[1])[0]![0]];
  }));
  return (version) => keys.filter((key) => version.settings[key] !== usual[key]).map((key) => SAID[key](version)).filter(Boolean).join(", ");
}

/** What the scores allow one to say: a version leads only when no other could match it by chance. */
function titleOf(versions: MeasuredVersion[]): string {
  const [top, ...others] = versions;
  if (!top) return "No version is measured on these messages";
  if (others.length === 0) return `${nameOf(top)} is the only one measured on these messages`;
  const close = others.filter((other) => !top.gaps[other.train_job]!.certain).length;
  if (close === others.length) return "No version is clearly better than the others";
  if (close === 0) return withLoss(`${nameOf(top)} is ahead of every other version`, nameOf(top), top.lost, true);
  return withLoss(`${nameOf(top)} scores highest, with ${plural(close, "other")} too close to call`, nameOf(top), top.lost, true);
}

/** What the games allow one to say. Between two versions that are too close, nobody is picked. */
function gamesTitle(versions: MeasuredVersion[], waiting: number[], games: number): { title: string; text: string } {
  const [top, second, ...others] = versions;
  const won = (version: MeasuredVersion) => Math.round(version.score * games);
  if (!top || !second) {
    const left = waiting.length > 0 ? `${waiting.length === 1 ? "Version" : "Versions"} ${spans(waiting)} ${waiting.length === 1 ? "hasn't" : "haven't"} played the games yet` : "";
    if (left) return { title: left, text: "Measure it to compare them. " };
    return { title: top ? `${nameOf(top)} wins ${won(top)} of ${games} games` : "No version has played the games yet", text: top ? "Nothing else to compare it with yet. " : "" };
  }
  const level = [top, ...[second, ...others].filter((other) => !top.gaps[other.train_job]!.certain)];
  if (level.length === 1) return { title: withLoss(others.length > 0 ? `${nameOf(top)} wins more games than every other version` : `${nameOf(top)} wins more games than ${lower(nameOf(second))}`, nameOf(top), top.lost, true), text: `${won(top)} of ${games} against ${won(second)}${others.length > 0 ? " for the next one" : ""}. ` };
  const named = level.toSorted((a, b) => a.version - b.version);
  return { title: `Versions ${listed(named.map((version) => String(version.version)))} are too close to tell`, text: `${listed(named.map((version) => String(won(version))))} of ${games} games. This many games only show large gaps. ` };
}

/** A method leads only when its gap with the usual one is real over several trainings. */
function methodTitle(methods: MethodScore[], versions: MeasuredVersion[]): string {
  const usual = METHOD_NAMES[methods.find((entry) => entry.usual)!.settings.method];
  const better = methods.filter((entry) => entry.against?.certain && entry.against.gain > 0).sort((a, b) => b.score - a.score)[0];
  const losing = versions.find((version) => version.lost && better?.versions.includes(version.version));
  if (better && losing) return `${METHOD_NAMES[better.settings.method]} is better than ${usual}, but ${lower(nameOf(losing))} ${losing.lost!.said}`;
  return better ? `${METHOD_NAMES[better.settings.method]} is better than ${usual}` : `No method is better than ${usual}`;
}

function Methods({ methods }: { methods: MethodScore[] }) {
  const lines = [...methods].sort((a, b) => b.score - a.score);
  const usual = METHOD_NAMES[lines.find((entry) => entry.usual)!.settings.method];
  const narrow = useNarrow();
  const own = differences(lines, (Object.keys(SAID) as Tuned[]).filter((key) => key !== "seed"));
  return (
    <Section title="Methods, each trained with several seeds">
      <Table label="Methods" least={LEAST} columns={scoreSecond(narrow, [
        { label: "Method", width: "24%" }, { label: "Versions", width: 128 }, { label: "Score", width: 64, end: true }, { label: <Axis />, name: "95% range, from 0 to 100" },
        { label: `Against ${usual}`, width: 168, end: true }, { label: "Training", width: 80, end: true }, { label: "Memory", width: 80, end: true },
      ])}>
        {lines.map((entry) => (
          <Row key={entry.versions[0]}>{scoreSecond(narrow, [
            <Cell key="method" strong tip={own(entry)}>{METHOD_NAMES[entry.settings.method]}{own(entry) && <Aside>{own(entry)}</Aside>}</Cell>,
            <Cell key="versions" num>{entry.versions.join(", ")}</Cell>,
            <Cell key="score" end num strong>{percent(entry.score)}</Cell>,
            <Cell key="range"><Plot tight own={entry.usual} value={entry.score} low={entry.low} high={entry.high} best={lines[0]!.score} /></Cell>,
            <Cell key="gap" end num tone={entry.against?.certain ? undefined : "quiet"}>{entry.against ? gapOf(entry.against) : "–"}</Cell>,
            <Cell key="time" end num>{minutes(entry.training_seconds)}</Cell>,
            <Cell key="memory" end num>{entry.peak_memory_gb === null ? "–" : memory(entry.peak_memory_gb)}</Cell>,
          ])}</Row>
        ))}
      </Table>
      <Note>Each score is the average of the versions named beside it. {usual} is the simplest method, so it stays the default until another one is really better.</Note>
    </Section>
  );
}

/** Every trained version on one set of messages. The messages kept aside and the tests are never in the same table. */
export function Versions({ project, on }: { project: string; on: string }) {
  const router = useRouter();
  const narrow = useNarrow();
  const { studio, project: opened } = useStudio();
  const caution = opened?.tests.find((test) => test.id === on)?.caution;
  const [dataVersion, setDataVersion] = useState(useSearchParams().get("data") ?? "");
  const [chosen, setChosen] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const { data, error: unread } = useLoaded<Measured>(`/projects/${project}/versions?on=${on}${dataVersion && `&data=${encodeURIComponent(dataVersion)}`}`);
  if (unread) return <Notice tone="error">{unread}</Notice>;
  if (!data) return <Loading />;
  const aside = data.on === ASIDE;
  const games = opened?.game?.id === data.on ? data.questions : 0;
  const versions = [...data.versions].sort((a, b) => b.score - a.score || a.version - b.version);
  const top = versions[0];
  if (!top) return <Empty title={games > 0 ? gamesTitle(versions, data.waiting, games).title : titleOf(versions)} action={<ButtonLink kind="main" href="/new/">Train a new version</ButtonLink>}>{aside ? "They are measured at the end of each training." : games > 0 ? "A version appears here once it has played whole games. Its Score page can play them." : "A version appears here once it has answered this test."}</Empty>;
  const picked = versions.find((version) => version.train_job === chosen) ?? [...versions].sort((a, b) => a.version - b.version)[0]!;
  const own = differences(versions);
  const models = new Set(versions.map((version) => version.model)).size > 1;
  const unseen = picked.state === "scored aside";
  const score = async () => {
    setBusy(true);
    setError("");
    try {
      await post(`/pipelines/${picked.pipeline_id}/tests`);
      router.push(`/run/?id=${picked.pipeline_id}`);
    } catch (problem) {
      setError(messageOf(problem));
      setBusy(false);
    }
  };
  return (
    <>
      <Answer title={games > 0 ? gamesTitle(versions, data.waiting, games).title : data.methods.length > 0 ? methodTitle(data.methods, versions) : titleOf(versions)}>
        {games > 0 && gamesTitle(versions, data.waiting, games).text}
        {lossesOf(versions.map((version) => ({ name: nameOf(version), lost: version.lost })))}
        {aside
          ? `Scores on the ${data.questions} messages kept aside from training, for the versions made from data set ${data.data_version}. They resemble the examples, so they are easier than a test. Choose a method here, then show the tests to that version only.`
          : games > 0 ? `All played the same ${games} games, which no version was trained on. Don't choose settings from them: a version picked on them looks better than it is.`
          : `Scores on the ${lower(data.name)}, ${data.questions} messages that no version was trained on. Don't choose settings from this test: a version picked on it looks better than it is. ${caution ?? ""}`}
      </Answer>
      {error && <Refusal>{error}</Refusal>}
      {data.methods.length > 0 && <Methods methods={data.methods} />}
      <Section title="" aside={aside && (data.data_versions.length > 1 || unseen) && <Bar>{data.data_versions.length > 1 && <Picker label="Data set" value={String(data.data_version)} onChange={setDataVersion} options={data.data_versions.map((entry) => ({ value: String(entry), label: `Data set ${entry}` }))} />}{unseen && <Button disabled={busy} onClick={() => void score()}>Score version {picked.version} on the tests</Button>}</Bar>}>
        <Table label={`Versions on ${lower(data.name)}`} pick least={LEAST} columns={scoreSecond(narrow, [
          { label: "Version", width: models ? 224 : 104 }, { label: "Method", width: models ? 216 : "24%" },
          { label: games > 0 ? "Won" : "Score", width: 64, end: true }, { label: <Axis />, name: "95% range, from 0 to 100" }, { label: `Against version ${picked.version}`, width: 184, end: true },
          { label: "Training", width: 80, end: true }, ...(models ? [] : [{ label: "Memory", width: 80, end: true }]), { label: "Price", width: 72, end: true },
        ])}>
          {[...versions].sort((a, b) => b.version - a.version).map((version) => (
            <Row key={version.train_job} selected={version === picked}>{scoreSecond(narrow, [
              <PickCell key="version" strong onPick={() => setChosen(version.train_job)} note={models ? modelName(studio?.models, version.model) : undefined}>{nameOf(version)}</PickCell>,
              <Cell key="method" tip={own(version)}>{METHOD_NAMES[version.settings.method]}{own(version) && <Aside>{own(version)}</Aside>}</Cell>,
              <Cell key="score" end num strong>{games > 0 ? Math.round(version.score * games) : percent(version.score)}</Cell>,
              <Cell key="range" onPick={() => setChosen(version.train_job)}><Plot tight own value={version.score} low={version.low} high={version.high} best={top.score} /></Cell>,
              <Cell key="gap" end num tone={version !== picked && version.gaps[picked.train_job]!.certain ? undefined : "quiet"}>{version === picked ? "–" : gapOf(version.gaps[picked.train_job]!)}</Cell>,
              <Cell key="time" end num tip={memoryOf(version)} always>{minutes(version.training_seconds)}</Cell>,
              ...(models ? [] : [<Cell key="memory" end num>{version.peak_memory_gb === null ? "–" : memory(version.peak_memory_gb)}</Cell>]),
              <Cell key="price" end num>{version.gpu_usd > 0 ? usd(version.gpu_usd) : "Free"}</Cell>,
            ])}</Row>
          ))}
        </Table>
        <Fold title="How a gap is judged"><Paragraph>{helpOf(versions.length > 1 ? Object.values(picked.gaps)[0] : undefined, versions.length)}</Paragraph></Fold>
        {data.waiting.length > 0 && <Note>{data.waiting.length === 1 ? "Version" : "Versions"} {spans(data.waiting)} {data.waiting.length === 1 ? "has" : "have"} not {games > 0 ? "played these games" : "taken this test"}.{!aside && <> <OutLink href={asideHref(undefined)}>Compare on the messages kept aside</OutLink></>}</Note>}
        {games > 0 && <Note><OutLink href={`/benchmark/?view=versions&on=${opened!.main_test}`}>Compare on the {lower(opened!.tests.find((test) => test.id === opened!.main_test)!.name)}</OutLink></Note>}
        {on !== (opened?.game?.id ?? opened?.main_test) && <Note><OutLink href="/benchmark/?view=versions">Back to the {opened?.game ? "whole games" : "main test"}</OutLink></Note>}
        {aside && !unseen && <Note>Version {picked.version} has already seen the tests. <OutLink href={`/run/?id=${picked.pipeline_id}`}>Open its run</OutLink></Note>}
      </Section>
    </>
  );
}
