"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Check } from "lucide-react";
import { DropdownMenu } from "radix-ui";
import { useEffect, useRef } from "react";
import { Glyph } from "@/components/glyph";
import { Button, ButtonLink, TextButton } from "@/components/kit";
import { Squirrel } from "@/components/squirrel";
import { duration, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import { useTalk } from "@/lib/talk";
import type { Did, TalkTurn } from "@/lib/types";

const LONGEST_CHIP = 80;
const OWN_PAGES = ["/", "/saphira/"];

/** "claude-sonnet-5-6" as a person says it. */
export function nameOf(model: string): string {
  const [family = "", ...version] = model.replace(/^claude-/, "").split("-");
  return `Claude ${family.charAt(0).toUpperCase()}${family.slice(1)} ${version.join(".")}`;
}

function Models() {
  const { studio } = useStudio();
  const { model, choose } = useTalk();
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger className="plain">{nameOf(model)}</DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content className="menu" align="start" sideOffset={4}>
          {studio?.claude_models.map((name) => <DropdownMenu.Item key={name} className="menu-item" onSelect={() => choose(name)}>{nameOf(name)}{name === model && <Check size={14} aria-label="Chosen" />}</DropdownMenu.Item>)}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

/** What left this Mac in this conversation, and what one question can use at most. */
function Ledger() {
  const { studio } = useStudio();
  const { talk, cost } = useTalk();
  if (!studio) return null;
  const { claude, writer } = studio;
  const asked = talk.turns.filter((turn) => turn.status !== "open");
  const failed = asked.map((turn) => turn.sent).filter((sent) => sent.includes("failed")).at(-1);
  const sent = writer !== "claude" ? "Simulated: nothing is sent" : asked.length === 0 ? "Sent to Anthropic: nothing yet" : `Sent to Anthropic: ${failed ?? "your questions and scores"}`;
  return (
    <details className="ledger">
      <summary className="num"><span>{sent}</span><span>{usd(asked.reduce((sum, turn) => sum + turn.cost_usd, 0))}</span></summary>
      <div>
        Saphira runs on Claude, by Anthropic. Your questions, the settings, curves and scores go there, and sometimes failed answers to messages kept aside from training. Test messages, models and files stay on this Mac. One question can use {claude.calls} calls to Claude, {claude.looks} readings and {usd(cost)} at most. {usd(claude.left_usd)} of your {usd(claude.limit_usd)} limit is left.
      </div>
    </details>
  );
}

type Box = { label: string; button?: string; ledger?: boolean; fresh?: boolean; focus?: boolean; onSent?: () => void };
export function Composer({ label, button = "Ask", ledger, fresh, focus, onSent }: Box) {
  const { studio, off } = useStudio();
  const { draft, write, send, stop, working, error, cost, full } = useTalk();
  const box = useRef<HTMLTextAreaElement>(null);
  useEffect(() => { if (focus) box.current?.focus({ preventScroll: true }); }, [focus]);
  if (!studio) return null;
  const { claude, writer } = studio;
  const ready = Boolean(draft.trim()) && !working && !full && !off;
  const submit = () => { if (ready) { send(draft, fresh); box.current?.focus(); onSent?.(); } };
  return (
    <div className="composer">
      <form className="claude" aria-label="Ask Saphira" onSubmit={(event) => { event.preventDefault(); submit(); }}>
        <textarea
          ref={box} aria-label={label} placeholder={label} value={draft} maxLength={claude.question_chars} onChange={(event) => write(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); submit(); } }}
        />
        {(error || full) && <div className="claude-reply"><p className="refusal" role="alert">{error || `Claude has ${usd(claude.left_usd)} left of its ${usd(claude.limit_usd)} limit. Another question could pass it.`}</p></div>}
        <div className="claude-foot">
          <Models />
          <span className="claude-price num">{writer === "claude" ? `Up to ${usd(cost)}` : "Simulated"}</span>
          {working ? <Button onClick={stop}>Stop</Button> : <Button type="submit" kind="main" disabled={!ready}>{button}</Button>}
        </div>
      </form>
      {ledger && <Ledger />}
    </div>
  );
}

/** Whole questions that fill the box. They are never sent by themselves, because an answer costs something. */
export function Ideas({ questions, onPick }: { questions: string[]; onPick?: () => void }) {
  const { write } = useTalk();
  if (questions.length === 0) return null;
  const pick = (question: string) => { write(question); if (onPick) onPick(); else document.querySelector<HTMLTextAreaElement>(".composer textarea")?.focus(); };
  return <div className="ideas">{questions.map((question) => <button key={question} type="button" className="idea" onClick={() => pick(question)}>{question.length > LONGEST_CHIP ? `${question.slice(0, LONGEST_CHIP)}…` : question}</button>)}</div>;
}

function Steps({ looked, open }: { looked: Did[]; open: boolean }) {
  const seconds = looked.reduce((sum, step) => sum + step.seconds, 0);
  const cost = looked.reduce((sum, step) => sum + step.cost_usd, 0);
  const sent = looked.some((step) => step.place === "claude");
  return (
    <details className="did" open={open || undefined}>
      <summary><Glyph name="right" size={12} />{looked.length} {looked.length === 1 ? "step" : "steps"}, {duration(seconds)}, {cost > 0 ? usd(cost) : "free"}</summary>
      <ol>
        {looked.map((step, index) => (
          <li key={index} data-sent={step.place === "claude"}>
            <Glyph name={step.place === "claude" ? "out" : "check"} size={12} /><span>{step.title}</span><span>{step.place === "claude" ? "Sent to Anthropic" : "on this Mac"}</span><span>{step.seconds < 1 ? "<1 s" : duration(step.seconds)}</span><span>{step.cost_usd > 0 ? usd(step.cost_usd) : "free"}</span>
          </li>
        ))}
        {open && <li data-now="true"><Glyph name="dots" size={12} /><span>{sent ? "Claude is reading" : "Thinking"}</span><span /><span /><span /></li>}
      </ol>
    </details>
  );
}

function Her({ turn, latest }: { turn: TalkTurn; latest: boolean }) {
  const { answer, button } = turn;
  const settings = answer?.rows.some((row) => row.value) ?? false;
  const working = turn.status === "open";
  return (
    <section className="her" aria-label="Saphira">
      <Squirrel size={24} state={working ? "thinking" : latest ? "done" : undefined} />
      <div>
        {(working || turn.looked.length > 0) && <Steps looked={turn.looked} open={working} />}
        {turn.error && <p className="refusal">{turn.error}.{turn.cost_usd > 0 && ` It cost ${usd(turn.cost_usd)}.`}</p>}
        {answer && (
          <>
            {answer.lead && <p className="lead">{answer.lead}</p>}
            {answer.text && <p className="said-by-claude">{answer.text}</p>}
            {answer.rows.length > 0 && (
              <dl className={settings ? "rows advice" : "rows"}>
                {answer.rows.map((row, index) => <div key={index}><dt>{row.title}</dt>{settings && <dd>{row.value}</dd>}<dd>{row.text}</dd></div>)}
              </dl>
            )}
            {answer.next.length > 0 && <><h3>What to try next</h3><ul className="plain-list wide">{answer.next.map((line) => <li key={line}><span>{line}</span></li>)}</ul></>}
            {turn.notes.map((note) => <p key={note} className="checked"><b>Checked by the studio.</b> {note}</p>)}
            {button && <div className="buttons"><ButtonLink kind={latest ? "main" : undefined} href={button.href}>{button.label}</ButtonLink>{button.href.startsWith("/new/") && <span className="quiet">Opens the form, filled in. Nothing starts.</span>}</div>}
          </>
        )}
      </div>
    </section>
  );
}

export function Thread() {
  const { talk } = useTalk();
  const box = useRef<HTMLDivElement>(null);
  const newest = useRef<HTMLDivElement>(null);
  const last = talk.turns.at(-1);
  const amount = talk.turns.length;
  useEffect(() => {
    const [own, exchange] = [box.current, newest.current];
    if (!own || !exchange) return;
    if (own.closest(".panel")) own.scrollTop += exchange.getBoundingClientRect().top - own.getBoundingClientRect().top;
    else exchange.scrollIntoView({ block: "start" });
  }, [amount, last?.status]);
  return (
    <div ref={box} className="thread" aria-live="polite">
      {talk.turns.map((turn) => <div key={turn.id} ref={turn === last ? newest : undefined} className="exchange"><p className="you">{turn.question}</p><Her turn={turn} latest={turn === last} /></div>)}
    </div>
  );
}

const QUESTIONS: Record<string, (version: number | undefined) => string[]> = {
  "/data/": () => ["What is missing in my examples?"],
  "/traces/": () => ["Which conversations make a good test?"],
  "/training/": () => ["Which settings should I try next?"],
  "/run/": () => ["Is it learning, or memorizing?"],
  "/new/": () => ["Which settings should I start with?"],
  "/evaluate/": (version) => (version ? [`What does version ${version} get wrong?`] : ["How are the answers scored?"]),
  "/benchmark/": (version) => (version ? [`What did version ${version} gain?`, "Which gaps are real?"] : ["Is a good prompt enough here?"]),
  "/models/inside/": () => ["What does this tell me?"],
  "/models/": (version) => (version ? ["Which version should I keep?"] : ["Which model should I start with?"]),
};

/** Beside every page except Home and Saphira's own, which already have the box. */
export const usePanel = () => {
  const { panel, setPanel } = useTalk();
  const allowed = !OWN_PAGES.includes(usePathname());
  return { allowed, open: panel && allowed, setPanel };
};

export function CallSaphira() {
  const { allowed, open, setPanel } = usePanel();
  if (!allowed) return null;
  return <button type="button" className="button call" aria-label="Ask Saphira" data-tip="Ask Saphira, ⌘J" data-tip-always aria-expanded={open} aria-controls="panel" onClick={() => setPanel(!open)}><Squirrel size={18} /></button>;
}

export function Panel({ latest }: { latest: number | undefined }) {
  const { allowed, open, setPanel } = usePanel();
  const { talk, open: show } = useTalk();
  const here = usePathname();
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      if (!allowed || !(event.metaKey || event.ctrlKey) || event.key !== "j") return;
      event.preventDefault();
      setPanel(!open);
      if (open) document.querySelector<HTMLElement>(".call")?.focus();
    };
    document.addEventListener("keydown", press);
    return () => document.removeEventListener("keydown", press);
  }, [allowed, open, setPanel]);
  if (!open) return null;
  const close = () => { setPanel(false); document.querySelector<HTMLElement>(".call")?.focus(); };
  return (
    <aside className="panel" id="panel" aria-label="Saphira" onKeyDown={(event) => { if (event.key === "Escape") close(); }}>
      <div className="head">
        <Squirrel size={20} /><h1>Saphira</h1>
        {talk.turns.length > 0 && <TextButton onClick={() => show(null)}>New</TextButton>}
        <Link className="icon-button" href="/saphira/" aria-label="Open as a page"><Glyph name="wide" /></Link>
        <button type="button" className="icon-button" aria-label="Close" onClick={close}><Glyph name="cross" /></button>
      </div>
      {talk.turns.length > 0 ? <Thread /> : <div className="thread"><p className="quiet">She reads the scores, curves and settings, and explains them. She never starts, spends or deletes anything.</p><Ideas questions={QUESTIONS[here]?.(latest) ?? []} /></div>}
      <Composer label="Ask about this page" ledger focus />
    </aside>
  );
}
