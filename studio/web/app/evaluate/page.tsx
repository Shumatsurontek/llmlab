"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { leadOf, promptOf, shortOf } from "@/components/benchmark";
import { Answer, Bar, Beside, ButtonLink, Cell, Empty, Kinds, Loading, LongCell, MessageCell, More, NoRow, Note, Notice, Picker, ReplyCell, Row, Split, Switch, Table, Tabs } from "@/components/kit";
import { Page } from "@/components/page";
import { lower, percent, upper } from "@/lib/format";
import { useBenchmark } from "@/lib/studio-context";
import type { Benchmark, GradedAnswer, Measurement } from "@/lib/types";
import { useCase } from "@/lib/use-case";
import { useLoaded } from "@/lib/use-loaded";

const PAGE = 50;
const RESULTS = [["wrong", "wrong"], ["half", "half right"], ["right", "right"]] as const;
type Shown = GradedAnswer["result"] | "";

function kindsOf(answers: GradedAnswer[]) {
  const found = new Map<string, { all: number; wrong: number }>();
  for (const answer of answers) {
    const kind = found.get(answer.test_cat) ?? { all: 0, wrong: 0 };
    found.set(answer.test_cat, { all: kind.all + 1, wrong: kind.wrong + Number(answer.result === "wrong") });
  }
  return [...found].map(([name, amounts]) => ({ name, ...amounts })).sort((a, b) => b.wrong / b.all - a.wrong / a.all || b.all - a.all);
}

function Answers({ data, wanted }: { data: Benchmark; wanted: string | null }) {
  const router = useRouter();
  const useful = useCase();
  const Said = useful.ruled ? LongCell : ReplyCell;
  const [show, setShow] = useState<Shown>("wrong");
  const [kind, setKind] = useState("");
  const [limit, setLimit] = useState(PAGE);
  const [beside, setBeside] = useState("");
  const places = data.lines.flatMap((line) => Object.entries(line.tests).map(([test, found]) => ({ line, test, key: found.key })));
  const lead = leadOf(data, data.main_test);
  const here = places.find((place) => place.key === wanted) ?? places.find((place) => place.test === data.main_test && place.line === (lead.lead ?? lead.best)) ?? places[0]!;
  const siblings = places.filter((place) => place.test === here.test);
  const { best, lead: trained } = leadOf(data, here.test);
  const nameOf = (line: typeof here.line) => shortOf(data, line, best);
  const rivals = siblings.filter((place) => place !== here);
  const usual = rivals.find((place) => place.line === (here.line === best ? trained : best));
  const other = rivals.find((place) => place.key === beside) ?? usual ?? rivals[0];
  const main = useLoaded<Measurement>(`/measurements/${here.key}`);
  const rival = useLoaded<Measurement>(other ? `/measurements/${other.key}` : "");
  const open = (key: string) => { setLimit(PAGE); router.replace(`/evaluate/?key=${key}`); };
  const column = (line: typeof here.line) => (line === best ? "Best prompt" : line.label);
  const options = (list: typeof places) => list.map((place) => ({ value: place.key, label: nameOf(place.line) }));
  const order = [...data.tests].filter((test) => places.some((place) => place.test === test.id)).sort((a, b) => Number(b.id === data.main_test) - Number(a.id === data.main_test));
  const toTest = (test: string) => {
    const same = places.find((place) => place.test === test && place.line === here.line) ?? places.find((place) => place.test === test);
    setBeside("");
    setKind("");
    if (same) open(same.key);
  };

  const answers = main.data?.answers ?? [];
  const kinds = kindsOf(answers);
  const wrong = answers.filter((answer) => answer.result === "wrong").length;
  const inKind = answers.map((answer, index) => ({ answer, index })).filter(({ answer }) => !kind || answer.test_cat === kind);
  const rows = inKind.filter(({ answer }) => !show || answer.result === show);
  const weak = kinds.filter((entry) => entry.wrong > 0).slice(0, 2).map((entry) => `${lower(entry.name)} (${entry.wrong} of ${entry.all})`).join(" and ");
  const name = here.line === best ? upper(promptOf(data, best.model)) : here.line.label;
  const verb = here.line.kind === "trained" || here.line === best ? " gets" : ":";
  const title = wrong > 0 ? `${name}${verb} ${wrong} of ${answers.length} wrong` : `${name}: nothing wrong`;
  const error = main.error || rival.error;
  const left = rows.length - limit;
  return (
    <Page
      title="Answers"
      tabs={<Tabs label="Test" value={here.test} onChange={toTest} options={order.map((test) => ({ value: test.id, label: `${test.name}, ${test.questions} messages` }))} />}
    >
      {error && <Notice tone="error">{error}</Notice>}
      {!main.data ? !error && <Loading /> : (
        <>
          <Answer title={title}>{weak ? `Weakest on ${weak}.${useful.half}` : "Pick another set-up to see its mistakes."} {data.tests.find((entry) => entry.id === here.test)?.caution}</Answer>
          <Split>
            <Kinds
              label="Type, with wrong answers" value={kind} onChange={(value) => { setKind(value); setLimit(PAGE); }}
              options={[{ name: "", wrong, all: answers.length }, ...kinds].map((entry) => ({ value: entry.name, label: entry.name || "All types", count: `${entry.wrong}/${entry.all}` }))}
            />
            <section>
              <Bar>
                <Beside><Picker label="Set-up" value={here.key} onChange={open} options={options(siblings)} />{other && <>next to<Picker label="Compared with" value={other.key} onChange={setBeside} options={options(rivals)} /></>}</Beside>
                <Switch
                  label="Result" value={show} onChange={(value) => { setShow(value as Shown); setLimit(PAGE); }}
                  options={[...RESULTS.filter(([value]) => useful.judged || value !== "half").map(([value, label]) => ({ value, label: `${inKind.filter(({ answer }) => answer.result === value).length} ${label}` })), { value: "", label: "All" }]}
                />
              </Bar>
              <Table label="Answers" least={useful.short ? 820 : 960} columns={[{ label: "Message" }, { label: useful.expected, ...useful.width(182, 150) }, { label: column(here.line), ...useful.width(120, 96) }, { label: "Result", ...(useful.short ? { width: 212, narrow: 160 } : { width: 124 }) }, { label: other ? column(other.line) : "", ...useful.width(100, 92) }]}>
                {rows.slice(0, limit).map(({ answer, index }) => (
                  <Row key={index}>
                    <MessageCell history={answer.history} speaker={answer.speaker}>{answer.question}</MessageCell>
                    {useful.ruled ? <LongCell quiet>{useful.expectedOf(answer)}</LongCell> : <Cell tone="quiet" tip={upper(useful.expectedOf(answer))}>{upper(useful.expectedOf(answer))}</Cell>}
                    <Said>{answer.answer}</Said>
                    <Cell tone={answer.result === "right" ? "right" : "quiet"} tip={answer.reason}>{answer.reason}</Cell>
                    {rival.data ? <Said>{rival.data.answers[index]!.answer}</Said> : <Cell />}
                  </Row>
                ))}
                {rows.length === 0 && <NoRow span={5}>None here.</NoRow>}
              </Table>
              {left > 0 && <More onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, left)} more</More>}
              <Note>{data.rule} {useful.judged && `${useful.scoredBy(main.data.judge)}. `}{data.columns.map((column) => `${data.metrics[column]}: ${percent(main.data!.metrics[column] ?? 0)}`).map((text) => `${text}. `).join("")}{main.data.metrics.variety !== undefined && `${data.metrics.variety}: ${percent(main.data.metrics.variety)}.`}</Note>
            </section>
          </Split>
        </>
      )}
    </Page>
  );
}

function FromQuery() {
  const wanted = useSearchParams().get("key");
  const { data, error } = useBenchmark();
  if (!data) return <Page title="Answers">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  if (!data.lines.some((line) => Object.keys(line.tests).length > 0)) return <Page title="Answers"><Empty title="No answers yet" action={<ButtonLink kind="main" href="/training/">Go to training</ButtonLink>}>They appear when the first version is scored.</Empty></Page>;
  return <Answers data={data} wanted={wanted} />;
}

export default function AnswersPage() {
  return <Suspense><FromQuery /></Suspense>;
}
