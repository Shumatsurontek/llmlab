"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Check } from "lucide-react";
import { DropdownMenu } from "radix-ui";
import { useCallback, useEffect, useRef, useState } from "react";
import { Glyph } from "@/components/glyph";
import { Button, ButtonLink, Field, Refusal, TextButton } from "@/components/kit";
import { Squirrel } from "@/components/squirrel";
import { AddFiles } from "@/components/traces";
import { Trade } from "@/components/trade";
import { count, duration, ended, plural, size, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import { useTalk } from "@/lib/talk";
import type { Did, Fact, Studio, TalkTurn } from "@/lib/types";

const LONGEST_CHIP = 80;
const MOST_NAME = 60;
const OWN_PAGES = ["/", "/saphira/"];

/** "claude-sonnet-5-6" as a person says it. */
export function nameOf(model: string): string {
  const [family = "", ...version] = model.replace(/^claude-/, "").split("-");
  return `Claude ${family.charAt(0).toUpperCase()}${family.slice(1)} ${version.join(".")}`;
}

export function Models() {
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
  const { studio, project } = useStudio();
  const stays = project?.stays_here ?? true;
  const { talk, cost } = useTalk();
  if (!studio) return null;
  const { claude, writer } = studio;
  const asked = talk.turns.filter((turn) => turn.status !== "open" && !turn.about.import);
  const files = talk.turns.reduce((sum, turn) => sum + (turn.about.files?.length ?? 0), 0);
  const failed = asked.map((turn) => turn.sent).filter((sent) => sent.includes("answers")).at(-1);
  const sent = writer !== "claude" ? "Simulated: nothing is sent" : asked.length === 0 ? "Sent to Anthropic: nothing yet" : `Sent to Anthropic: ${failed ?? "your questions and scores"}`;
  return (
    <details className="ledger">
      <summary className="num">{files > 0 && <span>On this Mac: {plural(files, "file")}</span>}<span>{sent}</span><span>{usd(asked.reduce((sum, turn) => sum + turn.cost_usd, 0))}</span></summary>
      <div>
        Saphira runs on Claude, by Anthropic. Your questions, the settings, curves and scores go there{stays ? ". The answers of this use case don’t" : ", and sometimes failed answers to messages kept aside from training"}. Test messages, models and the files you drop stay on this Mac: she only gets counts of them. One question can use {claude.calls} calls to Claude, {claude.looks} readings and {usd(cost)} at most. {usd(claude.left_usd)} of your {usd(claude.limit_usd)} limit is left.
      </div>
    </details>
  );
}

type Asking = { name: string; label: string; button: string; value: string; onChange: (text: string) => void; onSubmit: () => void; working: boolean; onStop: () => void; ready: boolean; refusal: string; cost: number; files?: React.ReactNode; focus?: boolean };
/** The box to write to Claude in. It always shows the most that sending costs. */
export function AskBox({ name, label, button, value, onChange, onSubmit, working, onStop, ready, refusal, cost, files, focus }: Asking) {
  const { studio } = useStudio();
  const box = useRef<HTMLTextAreaElement>(null);
  useEffect(() => { if (focus) box.current?.focus({ preventScroll: true }); }, [focus]);
  if (!studio) return null;
  const { closed } = studio.claude;
  const can = ready && Boolean(value.trim()) && !working;
  const submit = () => { if (can) { onSubmit(); box.current?.focus(); } };
  return (
    <form className="claude" aria-label={name} onSubmit={(event) => { event.preventDefault(); submit(); }}>
      <textarea
        ref={box} aria-label={label} placeholder={label} value={value} maxLength={studio.claude.question_chars} onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); submit(); } }}
      />
      {refusal && <div className="claude-reply"><Refusal calm={refusal === closed}>{refusal}</Refusal></div>}
      <div className="claude-foot">
        {files}
        <Models />
        <span className="claude-price num">{studio.writer !== "claude" ? "Simulated" : !closed && `Up to ${usd(cost)}`}</span>
        {working ? <Button onClick={onStop}>Stop</Button> : <Button type="submit" kind="main" disabled={!can}>{button}</Button>}
      </div>
    </form>
  );
}
/** Why Claude can't be asked: its limit is almost used up. */
export const fullOf = (claude: Studio["claude"]) => claude.closed || `Claude has ${usd(claude.left_usd)} left of its ${usd(claude.limit_usd)} limit. Another question could pass it.`;

type Box = { label: string; button?: string; ledger?: boolean; fresh?: boolean; focus?: boolean; onSent?: () => void };
export function Composer({ label, button = "Ask", ledger, fresh, focus, onSent }: Box) {
  const { studio, off } = useStudio();
  const { draft, write, send, stop, working, error, cost, full, files } = useTalk();
  const { open: beside } = usePanel();
  const { add } = files;
  const addFiles = useCallback((given: File[]) => { add(given, fresh); onSent?.(); }, [add, fresh, onSent]);
  if (!studio) return null;
  return (
    <div className="composer">
      <AskBox
        name="Ask Saphira" label={label} button={button} value={draft} onChange={write} onSubmit={() => { send(draft, fresh); onSent?.(); }} working={working} onStop={stop}
        ready={!full && !off} refusal={error || (full ? fullOf(studio.claude) : "")} cost={cost} focus={focus}
        files={<AddFiles look="plain" within={beside ? ".panel" : undefined} busy={files.now !== "" || off} onFiles={addFiles}>Add files</AddFiles>}
      />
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

export function Steps({ looked, open }: { looked: Did[]; open: boolean }) {
  const seconds = looked.reduce((sum, step) => sum + step.seconds, 0);
  const cost = looked.reduce((sum, step) => sum + step.cost_usd, 0);
  const sent = looked.some((step) => step.place === "claude");
  return (
    <details className="did" open={open || undefined}>
      <summary><Glyph name="right" size={12} />{open && looked.length === 0 ? "Starting" : `${looked.length} ${looked.length === 1 ? "step" : "steps"}, ${duration(seconds)}, ${cost > 0 ? usd(cost) : "free"}`}</summary>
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

const Files = ({ files }: { files: { name: string; bytes: number }[] }) => (
  <div className="files">{files.map((file, index) => <span key={index} className="file"><Glyph name="file" /><span>{file.name}</span><span className="quiet num">{size(file.bytes)}</span></span>)}</div>
);

export const Facts = ({ rows, advice }: { rows: Fact[]; advice?: boolean }) => (
  <dl className={advice ? "rows advice" : "rows"}>{rows.map((row, index) => <div key={index}><dt>{row.title}</dt>{advice && <dd>{row.value}</dd>}<dd>{row.text}</dd></div>)}</dl>
);

/** The files being read, or why one can't be. Nothing is kept of a file that can't be read. */
function Reading() {
  const { files: { now, dropped, failure, add } } = useTalk();
  const own = useRef<HTMLDivElement>(null);
  useEffect(() => { own.current?.scrollIntoView({ block: "start" }); }, []);
  if (!now && !failure?.error) return null;
  return (
    <div ref={own} className="exchange">
      <Files files={dropped} />
      <section className="her" aria-label="Saphira">
        <Squirrel size={24} state={now ? "thinking" : "done"} />
        <div>
          {now ? <p className="quiet">Reading {now} on this Mac…</p> : (
            <>
              <p className="lead">{ended(failure!.error)}</p>
              <div className="buttons">
                {failure!.whole > 0 && <Button kind="main" onClick={failure!.retry}>Use the {count(failure!.whole)} whole lines</Button>}
                <AddFiles off busy={false} onFiles={add}>Choose another file</AddFiles>
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}

/** The form opens with the name written here. */
function named(href: string, name: string): string {
  const [path, query] = href.split("?");
  const filled = new URLSearchParams(query);
  filled.set("name", name.trim());
  return `${path}?${filled}`;
}

/** The use case that code found in the files. Its button opens the form, filled in. */
function Offer({ turn, latest }: { turn: TalkTurn; latest: boolean }) {
  const part = (name: string) => `/traces/?import=${turn.about.import}&part=${name}`;
  const offer = turn.answer?.offer;
  const [name, setName] = useState(offer?.name ?? "");
  return (
    <>
      {offer && <><h3>The use case I propose{!latest && offer.name && `: ${offer.name}`}</h3>{latest && <Field label="What do you want to call it?" value={name} maxLength={MOST_NAME} placeholder="Order questions" onChange={(event) => setName(event.target.value)} />}<Facts rows={offer.rows} /></>}
      <div className="buttons">
        {offer && <ButtonLink kind={latest ? "main" : undefined} href={named(offer.href, name)}>Open this use case</ButtonLink>}
        <ButtonLink href={part(offer ? "learn" : "read")}>{offer ? "Change it" : "Read the conversations"}</ButtonLink>
        <ButtonLink href={part("private")}>Check what is masked</ButtonLink>
      </div>
      {offer && <p className="quiet">Opens the form, filled in. Nothing is created until you press Create.</p>}
    </>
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
            {answer.reading && <><Trade found={answer.reading} /><Facts rows={answer.reading.rows.map((row) => ({ ...row, value: "" }))} /></>}
            {answer.rows.length > 0 && <Facts rows={answer.rows} advice={settings} />}
            {answer.next.length > 0 && <><h3>What to try next</h3><ul className="plain-list wide">{answer.next.map((line) => <li key={line}><span>{line}</span></li>)}</ul></>}
            {turn.about.import && <Offer turn={turn} latest={latest} />}
            {turn.notes.map((note) => <p key={note} className="checked"><b>Checked by the studio.</b> {note}</p>)}
            {button && <div className="buttons"><ButtonLink kind={latest ? "main" : undefined} href={button.href}>{button.label}</ButtonLink>{button.href.startsWith("/new/") && <span className="quiet">{button.href.endsWith("#prompts") ? "Opens the page where you start it. It is free." : "Opens the form, filled in. Nothing starts."}</span>}{button.href.startsWith("/start/") && <span className="quiet">Opens the page with this sentence. Nothing is sent.</span>}{button.href.startsWith("/dataset/") && <span className="quiet">Opens the search with these words. You press Search.</span>}{button.href.startsWith("/data/") && button.href.includes("change=") && <span className="quiet">Opens the page with this sentence. Nothing changes.</span>}</div>}
          </>
        )}
      </div>
    </section>
  );
}

/** Whether the conversation has something to show, a file being read included. */
export const useStarted = () => {
  const { talk, files } = useTalk();
  return talk.turns.length > 0 || files.now !== "" || Boolean(files.failure?.error);
};

export function Thread() {
  const { talk, files } = useTalk();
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
      {talk.turns.map((turn) => <div key={turn.id} ref={turn === last ? newest : undefined} className="exchange">{turn.about.files ? <Files files={turn.about.files} /> : <p className="you">{turn.question}</p>}<Her turn={turn} latest={turn === last} /></div>)}
      <Reading key={files.now || files.failure?.error} />
    </div>
  );
}

const ACTIVATIONS = "/models/inside/activations/";
const FILL_IN = "Fill in my next run, with a reason for each setting.";
const QUESTIONS: Record<string, (version: number | undefined) => string[]> = {
  "/data/": () => ["What is missing in my examples?", "What should I leave out of them?"],
  "/traces/": () => ["Which conversations make a good test?"],
  "/training/": () => ["Which settings should I try next?"],
  "/run/": () => ["Is it learning, or memorizing?"],
  "/new/": () => [FILL_IN],
  "/evaluate/": (version) => (version ? [`What does version ${version} get wrong?`] : ["How are the answers scored?"]),
  "/benchmark/": (version) => (version ? [`What did version ${version} gain, and what did it lose?`, "Which gaps are real?"] : ["Is a good prompt enough here?"]),
  "/models/inside/": () => ["What does this tell me?"],
  [ACTIVATIONS]: () => ["What am I looking at?"],
  "/models/": (version) => (version ? ["Which version should I keep?"] : ["Which model should I start with?"]),
};

/** Beside every page except Home and Saphira's own, which already have the box. */
export const usePanel = () => {
  const { panel, setPanel } = useTalk();
  const { game } = useStudio();
  const here = usePathname();
  const allowed = !OWN_PAGES.includes(here) && !here.startsWith("/agents/") && !game;
  return { allowed, open: panel && allowed, setPanel };
};

/** Asks for the form of the next version. The price of the question is on the button. */
export function FillIn() {
  const { studio } = useStudio();
  const { send, working, full, cost } = useTalk();
  const { setPanel } = usePanel();
  return <Button disabled={working || full} onClick={() => { send(FILL_IN); setPanel(true); }}><Squirrel size={16} />Have Saphira fill it in{cost > 0 && !studio?.claude.closed && <span className="quiet">up to {usd(cost)}</span>}</Button>;
}

export function CallSaphira() {
  const { allowed, open, setPanel } = usePanel();
  if (!allowed) return null;
  return <button type="button" className="button call" aria-label="Ask Saphira" data-tip="Ask Saphira, ⌘J" data-tip-always aria-expanded={open} aria-controls="panel" onClick={() => setPanel(!open)}><Squirrel size={18} /></button>;
}

export function Panel({ latest }: { latest: number | undefined }) {
  const { allowed, open, setPanel } = usePanel();
  const { open: show } = useTalk();
  const here = usePathname();
  const started = useStarted();
  const stays = useStudio().project?.stays_here ?? true;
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
        {started && <TextButton onClick={() => show(null)}>New</TextButton>}
        <Link className="icon-button" href="/saphira/" aria-label="Open as a page"><Glyph name="wide" /></Link>
        <button type="button" className="icon-button" aria-label="Close" onClick={close}><Glyph name="cross" /></button>
      </div>
      {started ? <Thread /> : <div className="thread"><p className="quiet">She reads the scores, curves and settings, and explains them. She never starts, spends or deletes anything.</p><Ideas questions={QUESTIONS[here]?.(latest) ?? []} /></div>}
      <Composer label="Ask about this page" ledger focus />
      {here === ACTIVATIONS && <p className="quiet small">{stays ? "On this page she only gets averages. The messages and both answers stay on this Mac." : "On this page, Ask sends her averages and both answers to the message shown, never the message. For a message you wrote, only averages."}</p>}
    </aside>
  );
}
