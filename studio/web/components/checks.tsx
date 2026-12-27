"use client";

import { BoxCell, Cell, Note, OutLink, Row, Table } from "@/components/kit";
import { count, minutes, plural } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { FixedCheck, OfferedCheck } from "@/lib/types";

const time = (check: OfferedCheck | FixedCheck) => `${"measured" in check && check.measured ? "" : "about "}${minutes(check.seconds)}`;
const points = (gap: number) => `${Math.round(gap * 100)} points`;

/** The benchmarks of a run: what each one measures, the smallest gap it can show and its time on this Mac. */
export function ChecksTable({ always = [], offered, instead, value, onChange }: { always?: FixedCheck[]; offered: OfferedCheck[]; instead: string; value: string[]; onChange: (names: string[]) => void }) {
  const [short, written] = [offered.filter((check) => !check.words), offered.filter((check) => check.words)];
  const game = useStudio().project?.game?.id;
  const row = (check: OfferedCheck) => (
    <Row key={check.id}>
      <BoxCell note={check.id === game ? "decides" : undefined} checked={value.includes(check.id)} onChange={(on) => onChange(offered.map((one) => one.id).filter((id) => (id === check.id ? on : value.includes(id))))}>{check.name}</BoxCell>
      <Cell tone="quiet" wrap>{check.measures}{check.in_your_test > 0 && ` ${count(check.in_your_test)} of its ${count(check.questions)} questions ${check.in_your_test === 1 ? "is" : "are"} already in your own test.`}</Cell><Cell end num>{points(check.smallest_gap)}</Cell><Cell end num>{time(check)}</Cell>
    </Row>
  );
  const four = offered.some((check) => check.times > 1);
  const chosen = offered.filter((check) => value.includes(check.id));
  const [own, first] = [[...always, ...chosen].reduce((sum, check) => sum + check.seconds, 0), chosen.reduce((sum, check) => sum + check.original_seconds, 0)];
  const fresh = chosen.filter((check) => check.original_seconds > 0).length;
  return (
    <>
      <Table label="Benchmarks" look="checks" least={640} columns={[{ label: "Benchmark", width: 220 }, { label: "What it measures" }, { label: "Sees a gap of", width: 136, end: true }, { label: "Time", width: 112, end: true }]}>
        {always.map((check) => (
          <Row key={check.id}>
            <BoxCell checked disabled note={check.decides ? "decides" : "always"}>{check.name}</BoxCell>
            <Cell tone="quiet" wrap>{check.measures}</Cell><Cell end num>{points(check.smallest_gap)}</Cell><Cell end num>{time(check)}</Cell>
          </Row>
        ))}
        {short.map(row)}
        {written.length > 0 && <tr className="between"><td colSpan={4}>{written.length > 1 ? "These two need" : "This one needs"} a written answer.{instead && ` The result counts how many came ${instead} instead.`}</td></tr>}
        {written.map(row)}
      </Table>
      {(always.length > 0 || chosen.length > 0) && <Note>{plural(always.length + chosen.length, "benchmark")}, about {minutes(own)} for each version, free on this Mac.{fresh > 0 && ` The first time, the original model takes ${fresh === 1 ? "the new one" : `the ${fresh} new ones`} too: about ${minutes(first)} more.`}</Note>}
      {four && <Note>Each question with four choices is asked four times, with its right answer at A, B, C and D. It counts as one question, and shows smaller losses. The time includes it.</Note>}
      <Note>Public questions, never used to train or to choose settings: {offered.map((check, index) => <span key={check.id}>{index > 0 && ", "}<OutLink href={check.link}>{check.source}</OutLink> (<OutLink href={check.licence_link}>{check.licence}</OutLink>)</span>)}.</Note>
    </>
  );
}
