"use client";

import { Balance } from "@/components/balance";
import { Answer, Cell, Notes, Progress, Row, Section, Table } from "@/components/kit";
import { StepPage } from "@/components/page";
import type { StepProps } from "@/components/steps";
import { eventsOf, Logs } from "@/components/steps/events";
import { count } from "@/lib/format";
import { useTopics } from "@/lib/studio-context";

type Checked = {
  pending: number; clean: number; problems: Record<string, number>; notices: string[];
  balance: { topic: Record<string, number>; language: Record<string, number> };
};

export function CheckStep({ step, run }: StepProps) {
  const labels = useTopics(run.pipeline!.project);
  const phase = eventsOf(run.events, step.loop, "check", "phase").at(-1);
  const progress = eventsOf(run.events, step.loop, "check", "progress").at(-1);
  const counting = progress && phase && progress.seq > phase.seq ? progress.payload : null;
  const found = step.status === "done" ? (step.outputs as unknown as Checked) : null;
  const problems = Object.entries(found?.problems ?? {}).sort((a, b) => b[1] - a[1]);
  return (
    <StepPage>
      {found
        ? <Answer title={found.pending === 0 ? "Nothing new to check" : `${count(found.clean)} of ${count(found.pending)} pass every check`}>{problems.length > 0 ? "The others stay out of the training, unless you correct them in the next step." : "You can read them in the next step."}</Answer>
        : <Answer title={phase?.payload.name ?? "Checking the examples"}>{counting ? `${count(counting.done)} of ${count(counting.total)}.` : "Form, repeats, copies of the test messages, and whether the meaning can be guessed."}</Answer>}
      {step.status === "running" && <Progress label="Checked" done={counting ? counting.done / counting.total : 0} />}
      {problems.length > 0 && (
        <Section title="Why examples stay out">
          <Table label="Why examples stay out" least={0} columns={[{ label: "Problem" }, { label: "Examples", width: 112, end: true }]}>
            {problems.map(([name, amount]) => <Row key={name}><Cell tip={name}>{name}</Cell><Cell end num>{count(amount)}</Cell></Row>)}
          </Table>
        </Section>
      )}
      {found && found.notices.length > 0 && <Notes items={found.notices} />}
      {found?.balance && <Balance summary={found.balance} names={labels} />}
      <Logs events={run.events} loop={step.loop} step="check" />
    </StepPage>
  );
}
