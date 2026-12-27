"use client";

import { useState } from "react";
import { Answer, Axis, CodeBlock, CopyButton, Fold, Cell, Bar, MessageCell, More, NoRow, Note, Notice, OutLink, Paragraph, PickCell, Picker, Plot, PlotWait, ReplyCell, Row, Section, Switch, Table } from "@/components/kit";
import { usePanel } from "@/components/saphira";
import { count, lower, METHOD_NAMES, modelName, percent, perAnswer, plural, size, upper, usd } from "@/lib/format";
import { promptText } from "@/lib/path";
import type { Baseline, Benchmark, BenchmarkLine, Measurement, Scoring, Versus } from "@/lib/types";
import { useCase } from "@/lib/use-case";
import { useLoaded } from "@/lib/use-loaded";
import { asideHref, firstOf, isPrompt, mostUntested } from "@/lib/setups";
import { gapOf, helpOf, lossesOf, scoreOf, verdictOf, withLoss, withoutThinking } from "@/lib/verdict";

const FIRST_ROWS = 10;
const ROOMY_ROWS = 7;
const WAITS: Record<Scoring, string> = { scoring: "Being scored", "scored aside": "Not on the tests yet", "not scored": "Not scored", scored: "Not scored on this test" };
const PLOT_WIDTH = "var(--range, clamp(200px, calc(100vw - 1110px), 400px))";
type Side = "worse" | "better";

export const idOf = (line: BenchmarkLine) => `${line.model} ${line.kind} ${line.train_job}`;

/** The set-ups of one test, best first, then what is not scored yet, then the reference answers. */
function linesOf(data: Benchmark, test: string) {
  const score = (line: BenchmarkLine) => scoreOf(line, test, data.main_metric) ?? -1;
  const place = (line: BenchmarkLine) => (line.kind === "reference" ? 2 : line.tests[test] ? 0 : 1);
  const timeOf = (line: BenchmarkLine) => line.tests[test]?.seconds ?? 0;
  return data.lines.filter((line) => line.tests[test] || (line.kind === "trained" && line.state !== "scored aside")).sort((a, b) => place(a) - place(b) || score(b) - score(a) || timeOf(a) - timeOf(b));
}

/** The version that a page speaks about, the latest one unless another is asked for, and the best prompt for the same model. */
export function leadOf(data: Benchmark, test: string, focus?: string) {
  const lines = linesOf(data, test);
  const trained = lines.filter((line) => line.kind === "trained" && line.tests[test]);
  const latest = [...trained].sort((a, b) => (b.version ?? 0) - (a.version ?? 0))[0];
  const lead = trained.find((line) => line.train_job === focus) ?? latest;
  const best = lines.find((line) => isPrompt(line) && (!lead || line.model === lead.model));
  return { lines, lead, best };
}


const severalIn = (data: Benchmark) => new Set(data.lines.filter(isPrompt).map((line) => line.model)).size > 1;

/** A set-up in a menu. */
export function shortOf(data: Benchmark, line: BenchmarkLine, best: BenchmarkLine | undefined): string {
  const name = line === best ? "Best prompt" : line.label;
  return isPrompt(line) && severalIn(data) ? `${name}, ${modelName(data.models, line.model)}` : name;
}

/** "the best prompt", or whose it is once versions come from several original models. */
export function promptOf(data: Benchmark, model: string): string {
  return severalIn(data) ? `the best prompt for ${modelName(data.models, model)}` : "the best prompt";
}

/** The highest score of a test when it belongs to another original model: a lead over a weak model must not hide it. */
export function highestOf(data: Benchmark, test: string, lead: BenchmarkLine): string {
  const first = linesOf(data, test).find((line) => line.kind !== "reference" && line.tests[test]);
  if (!first || first.model === lead.model) return "";
  const who = isPrompt(first) ? promptOf(data, first.model) : `${first.label}, made from ${modelName(data.models, first.model)},`;
  return `On this test, ${who} gets the highest score, ${percent(scoreOf(first, test, data.main_metric)!)}.`;
}

/** The sentence above the table is about one version. Another one with a real gap is named too. */
function othersApart(lines: BenchmarkLine[], lead: BenchmarkLine, test: string, prompt: string) {
  const others = lines.filter((line) => line.kind === "trained" && line !== lead && line.model === lead.model && line.verdicts[test]?.versus.certain);
  return [["behind", -1], ["ahead of", 1]].flatMap(([place, sign]) => {
    const found = others.filter((line) => Math.sign(line.verdicts[test]!.versus.gain) === sign).sort((a, b) => a.version! - b.version!);
    const names = found.map((line) => line.version);
    if (names.length === 0) return [];
    const who = names.length === 1 ? `Version ${names[0]} is` : `Versions ${names.slice(0, -1).join(", ")} and ${names.at(-1)} are`;
    return [[`${who} really ${place} ${prompt}.`, ...found.filter((line) => line.lost).map((line) => `${line.label} ${line.lost!.said}.`)].join(" ")];
  });
}

export function sayOf(data: Benchmark, test: string, focus?: string) {
  const { lines, lead, best } = leadOf(data, test, focus);
  const questions = data.tests.find((entry) => entry.id === test)!.questions;
  const verdict = lead?.verdicts[test];
  if (lead && verdict) {
    const side = (line: BenchmarkLine) => ({ score: scoreOf(line, test, data.main_metric)!, seconds: line.tests[test]!.seconds });
    const whose = promptOf(data, lead.model);
    const prompt = (kind: string) => side(lines.find((entry) => entry.kind === kind && entry.model === lead.model)!);
    const { title, text, detail } = verdictOf(lead.label, verdict, lead.lost, side(lead), prompt(verdict.best), questions, whose);
    return { title, text, more: [`${detail} ${highestOf(data, test, lead)}`.trim(), withoutThinking(lead.label, verdict, prompt(verdict.fast), whose), ...othersApart(lines, lead, test, whose)].filter(Boolean) };
  }
  const waits = lines.find((line) => line.kind === "trained");
  const bar = best ? `The best prompt gets ${percent(scoreOf(best, test, data.main_metric)!)}. That is the score to beat.` : "The original model and the best prompt are measured with the first version.";
  if (!waits && data.lines.some((line) => line.state === "scored aside")) return { title: "No version has seen the tests yet", text: bar, more: [] };
  return { title: waits ? `${waits.label} is ${waits.state === "scoring" ? "being scored" : "not scored yet"}` : "No version trained yet", text: bar, more: [] };
}

function Answers({ data, test, mine, rival, rivals, told, onRival }: {
  data: Benchmark; test: string; mine: BenchmarkLine; rival: BenchmarkLine; rivals: BenchmarkLine[]; told: boolean; onRival: (id: string) => void;
}) {
  const [side, setSide] = useState<Side>("worse");
  const useful = useCase();
  const [all, setAll] = useState(false);
  const own = useLoaded<Measurement>(`/measurements/${mine.tests[test]!.key}`);
  const other = useLoaded<Measurement>(`/measurements/${rival.tests[test]!.key}`);
  const between = useLoaded<Versus>(`/measurements/${mine.tests[test]!.key}/against/${rival.tests[test]!.key}`);
  const best = leadOf(data, test).best;
  const short = (line: BenchmarkLine) => shortOf(data, line, best);
  const error = own.error || other.error || between.error;
  if (error) return <Section title="Answers"><Notice tone="error">{error}</Notice></Section>;
  const pairs = (own.data?.answers ?? []).flatMap((answer, index) => {
    const theirs = other.data?.answers[index];
    return theirs ? [{ answer, theirs, index, gap: answer.share - theirs.share }] : [];
  });
  const found = { worse: pairs.filter((pair) => pair.gap < 0), better: pairs.filter((pair) => pair.gap > 0) };
  const seen: Record<string, number> = {};
  const rows = found[side]
    .map((pair) => ({ ...pair, turn: (seen[pair.answer.test_cat] = (seen[pair.answer.test_cat] ?? 0) + 1) }))
    .sort((a, b) => Math.abs(b.gap) - Math.abs(a.gap) || a.turn - b.turn || a.index - b.index);
  const loser = side === "worse" ? mine : rival;
  return (
    <Section title={`${short(mine)}, message by message`} aside={<Bar><Picker label="Against" value={idOf(rival)} onChange={onRival} options={rivals.map((line) => ({ value: idOf(line), label: `Against ${lower(short(line))}` }))} /><Switch label="Which answers" value={side} onChange={(value) => { setSide(value as Side); setAll(false); }} options={[{ value: "worse", label: `${found.worse.length} worse` }, { value: "better", label: `${found.better.length} better` }]} /></Bar>}>
      {between.data && !told && <Note>{gapOf(short(mine), lower(short(rival)), between.data)}</Note>}
      <Table label="Answers" look={useful.short ? "against" : undefined} least={900} columns={[{ label: "Message" }, { label: useful.expected, ...useful.width(216) }, { label: short(mine), ...useful.width(124) }, { label: loser === mine ? "Why it is wrong" : `Why ${lower(short(rival))} is wrong`, width: useful.short ? 248 : 132 }, { label: rival === best ? "Best prompt" : rival.label, ...useful.width(112) }]}>
        {rows.slice(0, all ? rows.length : FIRST_ROWS).map(({ answer, theirs, index }) => {
          const reason = (loser === mine ? answer : theirs).reason;
          return (
            <Row key={index}>
              <MessageCell history={answer.history} speaker={answer.speaker}>{answer.question}</MessageCell>
              <Cell tone="quiet" tip={upper(useful.expectedOf(answer))}>{upper(useful.expectedOf(answer))}</Cell>
              <ReplyCell>{answer.answer}</ReplyCell>
              <Cell tone="quiet" tip={reason}>{reason}</Cell>
              <ReplyCell>{theirs.answer}</ReplyCell>
            </Row>
          );
        })}
        {own.data && other.data && rows.length === 0 && <NoRow span={5}>None on this test.</NoRow>}
      </Table>
      {!all && rows.length > FIRST_ROWS ? <More onClick={() => setAll(true)}>Show all {rows.length}</More> : null}
    </Section>
  );
}

/** What the original receives in one set-up, so that a person can use it without the studio. */
export function Recipe({ data, kind, name, open }: { data: Benchmark; kind: Baseline; name: string; open?: boolean }) {
  const { system, examples, forced, thinking_tokens: thinking } = data.prompts[kind];
  return (
    <Fold title={`What ${name} sends to the model`} open={open}>
      {(system || examples.length > 0) && <Bar><CopyButton text={promptText({ system, examples })} /></Bar>}
      {system ? <CodeBlock>{system}</CodeBlock> : <Note>The message alone, with no instruction.</Note>}
      {examples.length > 0 && (
        <Table label="Examples in the prompt" least={0} columns={[{ label: "Example message" }, { label: "Example answer", width: "40%" }]}>
          {examples.map(([message, answer]) => <Row key={message}><MessageCell>{message}</MessageCell><ReplyCell>{answer}</ReplyCell></Row>)}
        </Table>
      )}
      {forced && <Note>Forced: a grammar given to llama.cpp lets the model write only what this project allows. The copied text doesn&apos;t include it, and can score lower without it.</Note>}
      {thinking > 0 && <Note>Thinking: the model writes up to {count(thinking)} tokens for itself before it answers.</Note>}
    </Fold>
  );
}

/** What the score doesn't show: whether the model lost other abilities, and what a version costs. */
function OtherAbilities({ data, lines }: { data: Benchmark; lines: BenchmarkLine[] }) {
  const several = severalIn(data);
  const shown = lines.filter((line) => line.general !== null && line.general_range);
  if (shown.length === 0) return null;
  const best = Math.max(...shown.map((line) => line.general!));
  const trained = shown.some((line) => line.general_gap);
  const fell = lossesOf(lines.map((line) => ({ name: line.label, lost: line.lost })));
  return (
    <Section title="Other abilities and cost">
      <Table label="Other abilities and cost" least={764} columns={[{ label: "Model" }, { label: "Score", width: 72, end: true }, { label: <Axis />, name: "95% range, from 0 to 100", width: PLOT_WIDTH }, { label: "File", width: 112, narrow: 84, end: true }, { label: "GPU cost", width: 128, narrow: 80, end: true }, { label: "Examples cost", width: 124, narrow: 112, end: true }]}>
        {shown.map((line) => (
          <Row key={idOf(line)}>
            <PickCell strong={line.kind === "trained"} note={several && line.kind !== "trained" ? modelName(data.models, line.model) : ""}>{line.kind === "trained" ? line.label : "Original"}</PickCell>
            <Cell end num strong>{percent(line.general!)}</Cell>
            <Cell><Plot tight value={line.general!} low={line.general_range![0]} high={line.general_range![1]} best={best} own={line.kind === "trained"} /></Cell>
            <Cell end num>{line.bytes ? size(line.bytes) : "–"}</Cell>
            <Cell end num>{line.gpu_usd === undefined ? "–" : line.gpu_usd > 0 ? usd(line.gpu_usd) : "Free"}</Cell>
            <Cell end num>{line.claude_usd === undefined ? "–" : line.claude_usd > 0 ? usd(line.claude_usd) : "Free"}</Cell>
          </Row>
        ))}
      </Table>
      <Note>{fell}{trained && !fell && "No version lost more than chance explains on what was measured. "}The table shows general questions only. {data.general.note} Examples are paid with your Claude plan, not in dollars.</Note>
    </Section>
  );
}

export function Results({ data, test, focus }: { data: Benchmark; test: string; focus?: string }) {
  const { lines, lead, best } = leadOf(data, test, focus);
  const [chosen, setChosen] = useState("");
  const [all, setAll] = useState(false);
  const useful = useCase();
  const extra = usePanel().open ? [] : data.columns;
  const [opponent, setOpponent] = useState("");
  const info = data.tests.find((entry) => entry.id === test)!;
  const scored = lines.filter((line) => line.tests[test]);
  const picked = scored.find((line) => idOf(line) === chosen) ?? lead ?? scored[0];
  const rivals = scored.filter((line) => line !== picked && line.kind !== "reference");
  const versions = scored.filter((line) => line.kind === "trained").length;
  const rival = rivals.find((line) => idOf(line) === opponent) ?? (picked === best ? (lead ?? scored.find((line) => line !== best && isPrompt(line))) : best);
  const top = Math.max(0, ...scored.filter((line) => line.kind !== "reference").map((line) => scoreOf(line, test, data.main_metric)!));
  const tight = lines.length > ROOMY_ROWS;
  const several = severalIn(data);
  const said = sayOf(data, test, focus);
  const first = firstOf(lines, test, best, picked);
  const others = lines.length - first.length;
  const flattered = scored.filter((line) => line.flattered && (line === lead || line === picked));
  const doubt = flattered.map((line, index) => (line === lead ? "This score may be flattered." : `The score of ${lower(line.label)} may be flattered${index > 0 ? " too" : ""}.`)).join(" ");
  const metric = (line: BenchmarkLine, name: string) => percent(line.tests[test]!.metrics[name] ?? 0);
  const methods = new Set(scored.flatMap((line) => line.settings?.method ?? [])).size > 1;
  const untested = data.lines.filter((line) => line.state === "scored aside").length;
  const noteOf = (line: BenchmarkLine) => {
    if (line.kind === "trained") return [methods ? METHOD_NAMES[line.settings!.method] : "", plural(line.examples ?? 0, "example"), line.kept_step === line.steps ? "last step" : `step ${count(line.kept_step ?? 0)}`].filter(Boolean).join(", ");
    return [line === best ? "best" : "", several ? modelName(data.models, line.model) : ""].filter(Boolean).join(", ");
  };
  return (
    <>
      <Answer title={said.title}>{[said.text, doubt, info.caution].filter(Boolean).join(" ")}</Answer>
      <Table label="Scores" look="scores" pick top tall={!tight} least={extra.length > 0 ? 860 : 520} columns={[{ label: "Set-up" }, useful.ruled ? { label: data.metrics[data.main_metric], width: 108, end: true } : { label: "Score", width: 72, end: true }, { label: <Axis />, name: "95% range, from 0 to 100", width: PLOT_WIDTH }, ...extra.map((name) => ({ label: data.metrics[name], width: 120, end: true })), { label: "Per answer", width: 124, end: true }]}>
        {(all ? lines : first).map((line) => {
          const found = line.tests[test];
          const own = line.kind === "trained";
          const person = line.kind === "reference";
          if (!found) return <Row key={idOf(line)}><PickCell note={noteOf(line)}>{line.label}</PickCell><Cell /><Cell><PlotWait best={top}>{WAITS[line.state ?? "not scored"]}</PlotWait></Cell>{extra.map((name) => <Cell key={name} />)}<Cell /></Row>;
          return (
            <Row key={idOf(line)} selected={line === picked} aside={person}>
              <PickCell strong={own} note={noteOf(line)} onPick={person ? undefined : () => setChosen(idOf(line))}>{line.label}</PickCell>
              <Cell end num strong>{metric(line, data.main_metric)}</Cell>
              <Cell onPick={person ? undefined : () => setChosen(idOf(line))}><Plot tight={tight} own={own} best={top} value={found.metrics[data.main_metric]!} low={found.low} high={found.high} /></Cell>
              {extra.map((name) => <Cell key={name} end num>{metric(line, name)}</Cell>)}
              <Cell end num>{person ? "–" : perAnswer(found.seconds, info.questions).replace(" ", "")}</Cell>
            </Row>
          );
        })}
      </Table>
      {others > 0 && <More aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Hide" : "Show"} {plural(others, "other set-up")}</More>}
      {untested > 0 && <Note>{plural(untested, "version has", "versions have")} not seen the tests. <OutLink href={asideHref(mostUntested(data.lines))}>Compare them on the messages kept aside</OutLink></Note>}
      <Fold title="How this is scored">
        {[...said.more, ...flattered.map((line) => line.flattered!), `${data.rule} Lines show the 95% range. ${useful.scoredBy(data.judge)}.${useful.judged ? " Reference answers come with the test and are judged the same way: they show how far to trust this judge." : ""} ${data.correction}`, helpOf(lead?.verdicts[test]?.versus, versions)].map((text) => <Paragraph key={text}>{text}</Paragraph>)}
        {picked && <Paragraph><OutLink href={`/evaluate/?key=${picked.tests[test]!.key}`}>Read every answer</OutLink></Paragraph>}
        {useful.ruled && <Paragraph><OutLink href="/judge/">See the rules and check the judge</OutLink></Paragraph>}
      </Fold>
      {best && (picked && isPrompt(picked) && picked !== best ? <Recipe key={idOf(picked)} data={data} kind={picked.kind as Baseline} name={`“${picked.label}”`} /> : <Recipe key={idOf(best)} data={data} kind={best.kind as Baseline} name="the best prompt" />)}
      {picked && rival && <Answers key={`${idOf(picked)} ${idOf(rival)} ${test}`} data={data} test={test} mine={picked} rival={rival} rivals={rivals} told={picked === lead && rival === best} onRival={setOpponent} />}
      <OtherAbilities data={data} lines={lines} />
    </>
  );
}
