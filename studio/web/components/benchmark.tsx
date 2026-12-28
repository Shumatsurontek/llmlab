"use client";

import { useState } from "react";
import { Answer, Aside, Axis, CodeBlock, CopyButton, Fold, Cell, Bar, MessageCell, More, NoRow, Note, Notice, OutLink, Paragraph, PickCell, Picker, Plot, PlotWait, ReplyCell, Row, Section, Switch, Table } from "@/components/kit";
import { LongerAnswers } from "@/components/longer-answers";
import { OtherPrompts } from "@/components/other-prompts";
import { usePanel } from "@/components/saphira";
import { count, lower, METHOD_NAMES, modelName, percent, perAnswer, plural, sameClock, sideBySide, size, upper, usd } from "@/lib/format";
import { promptText } from "@/lib/path";
import type { Baseline, Benchmark, BenchmarkLine, Measurement, Scoring, Versus } from "@/lib/types";
import { useCase } from "@/lib/use-case";
import { useLoaded } from "@/lib/use-loaded";
import { asideHref, CHOSEN_ON_TEST, chosenEarlier, firstOf, isPrompt, isScoring, mostUntested } from "@/lib/setups";
import { cutSaid, filledSaid, lengthenedSaid, orderSaid } from "@/lib/worth";
import { gapOf, helpOf, lossesOf, scoreOf, verdictOf, withLoss, withoutThinking } from "@/lib/verdict";

const FIRST_ROWS = 10;
const SENTENCES_UNDER_TITLE = 2;
const PLAIN = "prompt";
const ROOMY_ROWS = 7;
const WAITS: Record<Scoring, string> = { scoring: "Being scored", "scored aside": "Not on the tests yet", "not scored": "Not scored", scored: "Not scored on this test" };
const PLOT_WIDTH = "var(--range, clamp(200px, calc(100vw - 1110px), 400px))";
type Side = "worse" | "better";

export const idOf = (line: BenchmarkLine) => `${line.model} ${line.kind} ${line.train_job}`;

/** The set-ups of one test, best first, then what is not scored yet, then the reference answers. */
function linesOf(data: Benchmark, test: string) {
  const score = (line: BenchmarkLine) => scoreOf(line, test, data.main_metric) ?? -1;
  const place = (line: BenchmarkLine) => (line.kind === "reference" ? 2 : line.tests[test] ? 0 : 1);
  const faster = (one: BenchmarkLine, other: BenchmarkLine) => {
    const [mine, theirs] = [one.tests[test], other.tests[test]];
    return mine && theirs && sameClock(mine, theirs) ? mine.seconds - theirs.seconds : 0;
  };
  return data.lines.filter((line) => line.tests[test] || (line.kind === "trained" && line.state !== "scored aside")).sort((a, b) => place(a) - place(b) || score(b) - score(a) || faster(a, b));
}

/** The version that a page speaks about, the latest one unless another is asked for, and the best prompt for the same model, once it is chosen and scored. A higher score on the test never chooses it. */
export function leadOf(data: Benchmark, test: string, focus?: string) {
  const lines = linesOf(data, test);
  const trained = lines.filter((line) => line.kind === "trained" && line.tests[test]);
  const latest = [...trained].sort((a, b) => (b.version ?? 0) - (a.version ?? 0))[0];
  const lead = trained.find((line) => line.train_job === focus) ?? latest;
  const kind = lead?.verdicts[test]?.best;
  const best = lines.find((line) => (lead ? line.kind === kind && line.model === lead.model : isPrompt(line)));
  const plain = lines.find((line) => line.kind === PLAIN && line.model === lead?.model);
  return { lines, lead, best, plain };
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

/** A prompt that already beats the version is named before the others are scored: the person can stop there. */
export function higherOf(data: Benchmark, test: string, lead: BenchmarkLine): string {
  const first = linesOf(data, test).find((line) => isPrompt(line) && line.model === lead.model && line.tests[test]);
  if (!first || scoreOf(first, test, data.main_metric)! <= scoreOf(lead, test, data.main_metric)!) return "";
  return `A prompt already gets a higher score: “${lower(first.label)}”, ${percent(scoreOf(first, test, data.main_metric)!)}.`;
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

/** `text` holds the one or two sentences under the title. `cuts` and `notes` come after the table, and `more` with how it is scored. */
export function sayOf(data: Benchmark, test: string, focus?: string): { title: string; text: string[]; more: string[]; cuts?: string; notes?: string } {
  const { lines, lead, best } = leadOf(data, test, focus);
  const questions = data.tests.find((entry) => entry.id === test)!.questions;
  const verdict = lead?.verdicts[test];
  if (lead && verdict) {
    const side = (line: BenchmarkLine) => ({ score: scoreOf(line, test, data.main_metric)!, seconds: line.tests[test]!.seconds, timed: line.tests[test]!.timed, about: line.tests[test]!.about });
    const whose = promptOf(data, lead.model);
    const prompt = (kind: string) => side(lines.find((entry) => entry.kind === kind && entry.model === lead.model)!);
    const { title, text: gap, detail } = verdictOf(lead.label, verdict, lead.lost, side(lead), prompt(verdict.best), questions, whose);
    const text = [gap, verdict.less_right].filter(Boolean);
    const top = lines.find((entry) => entry.kind === verdict.best && entry.model === lead.model)!;
    const cuts = [cutSaid([{ name: lead.label, cut: lead.tests[test]!.cut }, { name: upper(whose), cut: top.tests[test]!.cut }]), orderSaid(data, test, lead, top)].filter(Boolean).join(" ");
    const ranOn = filledSaid(lines.filter((line) => line.model === lead.model).map((line) => ({ label: line.label, filled: line.tests[test]?.filled })), questions);
    const where = verdict.chosen_on === "test";
    const choice = where ? "" : `The best prompt was chosen on ${count(verdict.messages!)} messages kept aside, never on a test. Another one can score higher here by luck.`;
    return { title, text, cuts, notes: [ranOn, where && CHOSEN_ON_TEST, lead.changed[test]].filter(Boolean).join(" "), more: [choice, `${detail} ${highestOf(data, test, lead)}`.trim(), withoutThinking(lead.label, verdict, prompt(verdict.fast), whose), ...othersApart(lines, lead, test, whose)].filter(Boolean) };
  }
  const first = lead?.so_far[test];
  if (lead && first) return { title: first, text: [higherOf(data, test, lead) || `So far, ${lower(lead.label)} is compared with the plain prompt.`, lead.lost?.fell ?? ""].filter(Boolean), more: [highestOf(data, test, lead), ...othersApart(lines, lead, test, promptOf(data, lead.model))].filter(Boolean) };
  const waits = lines.find((line) => line.kind === "trained");
  const bar = best ? `The best prompt gets ${percent(scoreOf(best, test, data.main_metric)!)}. That is the score to beat.` : "The original model and the best prompt are measured with the first version.";
  if (!waits && data.lines.some((line) => line.state === "scored aside")) return { title: "No version has seen the tests yet", text: [bar], more: [] };
  return { title: waits ? `${waits.label} is ${waits.state === "scoring" ? "being scored" : "not scored yet"}` : "No version trained yet", text: [bar], more: [] };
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

/** What one version lost or kept outside its use case, next to its original, and what it cost. */
function OtherAbilities({ data, line, lines }: { data: Benchmark; line: BenchmarkLine; lines: BenchmarkLine[] }) {
  const fell = lossesOf(lines.filter((entry) => entry !== line).map((entry) => ({ name: entry.label, lost: entry.lost })));
  const checks = line.outside ?? [];
  if (checks.length === 0) return null;
  const unseen = data.general.unseen;
  const once = checks.filter((check) => check.once).map((check) => check.name).join(", ");
  return (
    <Section title={`${line.label}, elsewhere`} aside={<Aside>{[line.bytes && size(line.bytes), line.gpu_usd ? `${usd(line.gpu_usd)} to train` : "free to train"].filter(Boolean).join(", ")}</Aside>}>
      <Table label="Other abilities" least={0} columns={[{ label: "Benchmark" }, { label: "Original", width: 96, narrow: 68, end: true }, { label: line.label, width: 112, narrow: 84, end: true }, { label: "Change", width: 200, narrow: 84, end: true }]}>
        {checks.map((check) => {
          const { before, after, gap } = sideBySide(check.before, check.after, check.gap.gain);
          return (
            <Row key={check.id}>
              <Cell wrap>{check.name}</Cell>
              <Cell end num>{before}</Cell>
              <Cell end num strong>{after}</Cell>
              <Cell end num wrap tone={check.gap.certain ? undefined : "quiet"}>{check.gap.certain ? <span className={check.gap.gain < 0 ? "lost" : undefined}>{gap}</span> : `${gap}, could be chance`}</Cell>
            </Row>
          );
        })}
      </Table>
      {line.general === null && line.general_old && <Note>General questions were measured the old way. <OutLink href={`/run/?id=${line.pipeline_id}&loop=${line.loop}&step=score`}>Measure them again, free</OutLink></Note>}
      {(fell || unseen || once) && <Note>{[fell, once && `${once}: each question was asked once, the old way.`, unseen && `${unseen}.`].filter(Boolean).join(" ")}</Note>}
    </Section>
  );
}

export function Results({ data, project, test, focus, onScored }: { data: Benchmark; project: string; test: string; focus?: string; onScored: () => void }) {
  const { lines, lead, best, plain } = leadOf(data, test, focus);
  const [chosen, setChosen] = useState("");
  const [all, setAll] = useState(false);
  const useful = useCase();
  const extra = usePanel().open ? [] : data.columns;
  const [opponent, setOpponent] = useState("");
  const info = data.tests.find((entry) => entry.id === test)!;
  const scored = lines.filter((line) => line.tests[test]);
  const picked = scored.find((line) => idOf(line) === chosen) ?? lead ?? scored[0];
  const shortened = firstOf(lines, test, best ?? plain, picked, lead);
  const first = best ? shortened : lines.filter((line) => shortened.includes(line) || (isPrompt(line) && line.model === lead?.model));
  const rivals = scored.filter((line) => line !== picked && line.kind !== "reference" && (all || first.includes(line)));
  const versions = scored.filter((line) => line.kind === "trained").length;
  const rival = rivals.find((line) => idOf(line) === opponent) ?? (picked === best ? (lead ?? scored.find((line) => line !== best && isPrompt(line))) : (best ?? (picked === plain ? lead : plain)));
  const top = Math.max(0, ...scored.filter((line) => line.kind !== "reference").map((line) => scoreOf(line, test, data.main_metric)!));
  const tight = lines.length > ROOMY_ROWS;
  const several = severalIn(data);
  const said = sayOf(data, test, focus);
  const longer = data.longer !== null && data.longer.status !== "done";
  const lengthened = lengthenedSaid(data.longer, test, lead?.model);
  const others = lines.length - first.length;
  const shown = all ? lines : first;
  const flattered = scored.filter((line) => line.flattered && (line === lead || line === picked));
  const doubt = flattered.map((line, index) => (line === lead ? "This score may be flattered." : `The score of ${lower(line.label)} may be flattered${index > 0 ? " too" : ""}.`)).join(" ");
  const under = [...said.text, doubt].filter(Boolean).slice(0, SENTENCES_UNDER_TITLE);
  const metric = (line: BenchmarkLine, name: string) => percent(line.tests[test]!.metrics[name] ?? 0);
  const clock = (lead ?? best ?? scored[0])?.tests[test];
  const apart = (line: BenchmarkLine) => line.kind !== "reference" && !sameClock(line.tests[test]!, clock!);
  const methods = new Set(scored.flatMap((line) => line.settings?.method ?? [])).size > 1;
  const settled = best && chosenEarlier(scoreOf(best, test, data.main_metric), scored.filter((line) => line !== best && isPrompt(line) && line.model === best.model).map((line) => scoreOf(line, test, data.main_metric)!), lead?.verdicts[test]);
  const untested = data.lines.filter((line) => line.state === "scored aside").length;
  const cutIn = (line: BenchmarkLine) => {
    const { cut, filled, thoughts_cut: thoughts } = line.tests[test] ?? {};
    return [cut && `${count(cut.count)} cut`, filled && `${count(filled)} ran on`, thoughts && `${plural(thoughts, "thought")} cut`].filter(Boolean).join(", ");
  };
  const noteOf = (line: BenchmarkLine) => {
    if (line.kind === "trained") return [cutIn(line), methods ? METHOD_NAMES[line.settings!.method] : "", plural(line.examples ?? 0, "example"), line.kept_step === line.steps ? "last step" : `step ${count(line.kept_step ?? 0)}`].filter(Boolean).join(", ");
    return [line === best ? "best" : "", cutIn(line), several ? modelName(data.models, line.model) : ""].filter(Boolean).join(", ");
  };
  return (
    <>
      <Answer title={said.title}>{under.join(" ")}</Answer>
      {lead && data.others[lead.model] && (!longer || isScoring(data.others[lead.model]!)) && <OtherPrompts key={lead.model} project={project} model={lead.model} told={data.others[lead.model]!} onScored={onScored} />}
      <Table label="Scores" look="scores" pick top tall={!tight} least={extra.length > 0 ? 860 : 520} columns={[{ label: "Set-up" }, useful.ruled ? { label: data.metrics[data.main_metric], width: 108, end: true } : { label: "Score", width: 72, end: true }, { label: <Axis />, name: "95% range, from 0 to 100", width: PLOT_WIDTH }, ...extra.map((name) => ({ label: data.metrics[name], width: 120, end: true })), { label: "Per answer", width: 124, end: true }]}>
        {shown.map((line) => {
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
              <Cell end num>{person || apart(line) ? "–" : perAnswer(found, info.questions).replace(/ s$/, "s")}</Cell>
            </Row>
          );
        })}
      </Table>
      {others > 0 && <More aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Hide" : "Show"} {plural(others, "other set-up")}</More>}
      {settled && <Note>{settled}</Note>}
      {shown.some((line) => line.tests[test] && apart(line)) && <Note>No time is shown where it was measured in another way{lead ? ` than for ${lower(lead.label)}` : ""}: the two can&apos;t be compared.</Note>}
      {(lengthened || said.cuts) && <Note>{lengthened || said.cuts}</Note>}
      {data.longer && <LongerAnswers project={project} told={data.longer} onScored={onScored} />}
      <Note>{[under.includes(doubt) ? "" : doubt, `On the ${lower(info.name)}, ${count(info.questions)} messages.`, info.caution, said.notes].filter(Boolean).join(" ")}</Note>
      {data.left_out && <Note>{data.left_out}</Note>}
      {untested > 0 && <Note>{plural(untested, "version has", "versions have")} not seen the tests. <OutLink href={asideHref(mostUntested(data.lines))}>Compare them on the messages kept aside</OutLink></Note>}
      {data.tests.length > 1 && <Note>{data.tests.filter((entry) => entry.id !== test).map((entry) => <OutLink key={entry.id} href={`/benchmark/?view=setups&on=${entry.id}`}>See the {lower(entry.name)}, {count(entry.questions)} messages</OutLink>)}</Note>}
      <Fold title="How this is scored">
        {[...said.more, ...flattered.map((line) => line.flattered!), `${data.rule} Lines show the 95% range. ${useful.scoredBy(data.judge)}.${useful.judged ? " Reference answers come with the test and are judged the same way: they show how far to trust this judge." : ""} ${data.correction}`, helpOf(lead?.verdicts[test]?.versus, versions)].map((text) => <Paragraph key={text}>{text}</Paragraph>)}
        {picked && <Paragraph><OutLink href={`/evaluate/?key=${picked.tests[test]!.key}`}>Read every answer</OutLink></Paragraph>}
        {useful.ruled && <Paragraph><OutLink href="/judge/">See the rules and check the judge</OutLink></Paragraph>}
      </Fold>
      {picked && isPrompt(picked) && picked !== best ? <Recipe key={idOf(picked)} data={data} kind={picked.kind as Baseline} name={`“${picked.label}”`} /> : best && <Recipe key={idOf(best)} data={data} kind={best.kind as Baseline} name="the best prompt" />}
      {picked && rival && <Answers key={`${idOf(picked)} ${idOf(rival)} ${test}`} data={data} test={test} mine={picked} rival={rival} rivals={rivals} told={!best || (picked === lead && rival === best)} onRival={setOpponent} />}
      {picked?.kind === "trained" && <OtherAbilities data={data} line={picked} lines={lines} />}
    </>
  );
}
