"use client";

import Link from "next/link";
import { Check } from "lucide-react";
import { DropdownMenu } from "radix-ui";
import { useEffect, useRef, useState } from "react";
import { Glyph } from "@/components/glyph";
import { Button, ButtonLink, Fold, Paragraph, TextButton } from "@/components/kit";
import { get, messageOf, post } from "@/lib/api";
import { usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Asked } from "@/lib/types";

const BUSY_RETRY_MS = 3_000;
const LONGEST_CHIP = 80;
const SHOWN_MS = 3_600_000;
const CLOSED = "studio-closed-answer";

/** "claude-sonnet-5-6" as a person says it. */
const nameOf = (model: string) => {
  const [family = "", ...version] = model.replace(/^claude-/, "").split("-");
  return `Claude ${family.charAt(0).toUpperCase()}${family.slice(1)} ${version.join(".")}`;
};

function Models({ models, value, onChange }: { models: string[]; value: string; onChange: (model: string) => void }) {
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger className="plain">{nameOf(value)}</DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content className="menu" align="start" sideOffset={4}>
          {models.map((model) => <DropdownMenu.Item key={model} className="menu-item" onSelect={() => onChange(model)}>{nameOf(model)}{model === value && <Check size={14} aria-label="Chosen" />}</DropdownMenu.Item>)}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

type Place = { pipeline: string; loop: number };
/** `ideas` are whole questions under the box. `idea` is a short one inside it, for a narrow place. */
type Props = { label: string; place?: Place; ideas?: string[]; idea?: { label: string; question: string }; beat?: unknown };

/** One question, one answer. The answer may end with one button, which only opens a page. The greatest cost is shown before sending. */
export function AskClaude({ label, place, ideas = [], idea, beat }: Props) {
  const { studio, off, reload } = useStudio();
  const project = studio?.projects[0]?.id;
  const [text, setText] = useState("");
  const [model, setModel] = useState("");
  const [asked, setAsked] = useState<Asked | null>(null);
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const [closed, setClosed] = useState("");
  useEffect(() => setClosed(localStorage.getItem(CLOSED) ?? ""), []);
  const box = useRef<HTMLTextAreaElement>(null);
  const path = project && `/projects/${project}/ask`;
  const query = place ? `?pipeline_id=${place.pipeline}&loop=${place.loop}` : "";
  useEffect(() => {
    if (!path || off) return;
    let current = true;
    get<Asked>(`${path}${query}`).then((found) => current && setAsked(found)).catch((problem) => current && setError(messageOf(problem)));
    return () => { current = false; };
  }, [path, query, off, beat]);
  const busy = sending || Boolean(asked?.busy);
  useEffect(() => {
    if (!asked?.busy || sending || !path) return;
    const timer = window.setTimeout(() => get<Asked>(`${path}${query}`).then(setAsked).catch((problem) => setError(messageOf(problem))), BUSY_RETRY_MS);
    return () => window.clearTimeout(timer);
  }, [asked, sending, path, query]);
  if (!studio) return null;

  const { claude, claude_models: models, writer } = studio;
  const chosen = model || models[0]!;
  const cost = claude.ask_usd[chosen] ?? 0;
  const full = cost > claude.left_usd + 1e-9;
  const send = async () => {
    if (!text.trim() || busy || full) return;
    setSending(true);
    setError("");
    try {
      setAsked(await post<Asked>(path!, { question: text.trim(), pipeline_id: place?.pipeline ?? null, loop: place?.loop ?? null, model: chosen, max_usd: cost }));
      setText("");
    } catch (problem) {
      setError(messageOf(problem));
    }
    setSending(false);
    void reload();
  };
  const fill = (question: string) => { setText(question.slice(0, claude.question_chars)); box.current?.focus(); };
  const fresh = asked?.last;
  const last = fresh && fresh.id !== closed && Date.now() - Date.parse(fresh.created_at) < SHOWN_MS ? fresh : null;
  const close = () => { localStorage.setItem(CLOSED, last!.id); setClosed(last!.id); box.current?.focus(); };
  const price = writer !== "claude" ? "Simulated" : `Up to ${usd(cost)}`;
  const ready = Boolean(text.trim()) && !busy && !full && !off;
  return (
    <>
      <form className="claude" aria-label={label} onSubmit={(event) => { event.preventDefault(); void send(); }}>
        <textarea
          ref={box} aria-label={label} placeholder={label} value={text} maxLength={claude.question_chars} disabled={sending} onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void send(); } }}
        />
        <div className="claude-reply" aria-live="polite" hidden={!busy && !last && !error && !full}>
          {error ? <p className="refusal">{error}</p> : full ? <p>Claude has {usd(claude.left_usd)} left of its {usd(claude.limit_usd)} limit. Another question could pass it.</p> : busy ? <p>Claude is reading the results…</p> : last && (
            <div className="claude-answer">
              <p className="small">{last.question}</p>
              <p className="said-by-claude">{last.answer}</p>
              {last.refused && <p className="small">{last.refused}</p>}
              {last.button && <ButtonLink href={last.button.href}>{last.button.label}</ButtonLink>}
              <Fold title="Details">
                {last.button?.about && <Paragraph>{last.button.about}</Paragraph>}
                <Paragraph>{last.read}{last.cost_usd > 0 && ` This answer cost ${usd(last.cost_usd)}.`}</Paragraph>
              </Fold>
              <p className="small"><TextButton onClick={close}>Close</TextButton></p>
            </div>
          )}
        </div>
        <div className="claude-foot">
          {idea ? <button type="button" className="plain" onClick={() => fill(idea.question)}>{idea.label}</button> : <><Link className="plain" href="/new/?examples=100">Add examples</Link><Models models={models} value={chosen} onChange={setModel} /></>}
          <span className="claude-price small num">{price}</span>
          {idea ? <Button type="submit" kind="main" round aria-label={`Ask Claude, ${price.toLowerCase()}`} disabled={!ready}><Glyph name="up" size={16} /></Button> : <Button type="submit" kind="main" disabled={!ready}>{sending ? "Asking…" : "Ask Claude"}</Button>}
        </div>
      </form>
      {ideas.length > 0 && <div className="ideas">{ideas.map((question) => <button key={question} type="button" className="idea" onClick={() => fill(question)}>{question.length > LONGEST_CHIP ? `${question.slice(0, LONGEST_CHIP)}…` : question}</button>)}</div>}
    </>
  );
}
