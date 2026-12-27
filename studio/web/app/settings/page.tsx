"use client";

import { useEffect, useState } from "react";
import { Button, Cell, Choice, Code, Field, Loading, Note, Notice, OutLink, Paragraph, Progress, Row, Section, Settings, Table } from "@/components/kit";
import { Page } from "@/components/page";
import { get, messageOf, post } from "@/lib/api";
import { limitUsd, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import { currentTheme, setTheme, type Theme, THEMES } from "@/lib/theme";
import type { Studio } from "@/lib/types";

type Claude = { config_dir: string; signed_in: boolean; email: string; plan: string; error: string };

function ClaudeAccount() {
  const [claude, setClaude] = useState<Claude | null>(null);
  const [folder, setFolder] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const show = (answer: Claude) => {
    setClaude(answer);
    setFolder(answer.config_dir);
  };
  const { off } = useStudio();
  useEffect(() => {
    if (!off) get<Claude>("/claude").then(show).catch((problem) => setError(messageOf(problem)));
  }, [off]);
  const save = async () => {
    setBusy(true);
    setError("");
    try {
      show(await post<Claude>("/claude", { config_dir: folder }));
    } catch (problem) {
      setError(messageOf(problem));
    }
    setBusy(false);
  };
  if (!claude && off) return null;
  if (!claude && !error) return <Note>Asking Claude Code which account it uses…</Note>;
  return (
    <>
      {error && <Notice tone="error">{error}</Notice>}
      {claude && (claude.signed_in
        ? <Paragraph>Signed in as {claude.email}{claude.plan && `, ${claude.plan} plan`}.</Paragraph>
        : <Notice tone="error">No account in this folder. Run <Code>claude auth login</Code> with it first.</Notice>)}
      <form className="inline-form" onSubmit={(event) => { event.preventDefault(); void save(); }}>
        <Field label="Claude configuration folder" value={folder} onChange={(event) => setFolder(event.target.value)} placeholder="~/.claude" />
        <Button type="submit" disabled={busy || folder === claude?.config_dir}>Use this folder</Button>
      </form>
      <Note>To use another account, sign in once with <Code>CLAUDE_CONFIG_DIR=~/.claude-personal claude auth login</Code>, then enter that folder. The studio saves the folder and never the address.</Note>
    </>
  );
}

function Look() {
  const [theme, setChosen] = useState<Theme>("dark");
  useEffect(() => setChosen(currentTheme()), []);
  return (
    <Settings>
      <Choice label="Theme" value={theme} onChange={(value) => { setTheme(value as Theme); setChosen(value as Theme); }} options={(Object.keys(THEMES) as Theme[]).map((value) => ({ value, label: THEMES[value] }))} />
    </Settings>
  );
}

function Limits({ studio }: { studio: Studio }) {
  const { budget, claude, limits, prices } = studio;
  const rows: [string, string | number][] = [
    ["Paid GPU jobs, all together", usd(budget.limit_usd)], ["Jobs at the same time", `1, or ${limits.side_by_side} side by side`], ["Versions per run", limits.max_loops], ["Proposals per project", limits.proposals],
    ["Claude use, all together", usd(claude.limit_usd)], ["Examples per Claude call", limits.examples_per_call], ["Turns per Claude call", limits.claude_turns], ["Time per Claude call", `${limits.claude_seconds} s`],
    ...Object.entries(limits.claude_write_usd).map(([model, write]): [string, string] => [`One call to ${model}, to write examples or to check them`, `${usd(write)} or ${usd(limits.claude_read_usd[model] ?? 0)}`]),
    ...(studio.writer === "claude" ? Object.entries(claude.ask_usd).map(([model, most]): [string, string] => [`One question to ${model}`, usd(most)]) : []),
  ];
  return (
    <>
      <div id="modal">
        <Section title={studio.trainer === "fake" ? "Modal, simulated" : "Modal"} reading>
          <Paragraph>{usd(budget.spent_usd)} spent of {limitUsd(budget.limit_usd)}{budget.estimated_usd > 0 && `, ${usd(budget.estimated_usd)} of it an estimate`}{budget.held_usd > 0 && `, ${usd(budget.held_usd)} held for the job in progress`}. The studio refuses a job that could pass this limit.</Paragraph>
          <Progress label="Budget used" done={budget.spent_usd / budget.limit_usd} held={budget.held_usd / budget.limit_usd} />
          <Note>Set the same limit at Modal, which also covers anything started outside the studio: <OutLink href={prices.budget_page}>Usage and billing</OutLink>, then Workspace budget.</Note>
        </Section>
      </div>
      <Section title="Limits" reading>
        <Table label="Limits" least={0} columns={[{ label: "Limit" }, { label: "Value", width: 160, end: true }]}>
          {rows.map(([name, value]) => <Row key={name}><Cell wrap>{name}</Cell><Cell end num>{value}</Cell></Row>)}
        </Table>
        <Note>{claude.closed || `Claude has ${usd(claude.left_usd)} left.`} A new run or a question that could pass its limit is refused before it starts. A run you already approved keeps its own limit.</Note>
        <Note>These limits are fixed in the studio. Training settings are in each run, with its price. Modal prices read on {prices.checked_on} from <OutLink href={prices.source}>modal.com/pricing</OutLink></Note>
      </Section>
    </>
  );
}

export default function SettingsPage() {
  const { studio, error } = useStudio();
  return (
    <Page title="Settings">
      <Section title="Look"><Look /></Section>
      <Section title="Claude" reading><ClaudeAccount /></Section>
      {studio ? <Limits studio={studio} /> : !error && <Loading />}
    </Page>
  );
}
