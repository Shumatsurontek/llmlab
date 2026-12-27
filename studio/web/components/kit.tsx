"use client";

import type { Speaker } from "@/lib/types";
import Link from "next/link";
import { Check, ChevronDown, ChevronRight } from "lucide-react";
import { AlertDialog, Slot } from "radix-ui";
import { Fragment, useEffect, useRef, useState } from "react";
import { hasWords, pieces } from "@/lib/emoji";
import { count as countOf, firstTaught, percent, plural } from "@/lib/format";
import { useCase } from "@/lib/use-case";

type Children = { children?: React.ReactNode };

/** The sentence that states the result, what stands behind it, and a few facts at the right. */
export function Answer({ title, children, facts, action }: Children & { title: string; facts?: [string, string][]; action?: React.ReactNode }) {
  return (
    <section className="answer">
      <div aria-live="polite"><h2>{title}</h2>{children && <p>{children}</p>}</div>
      {facts && <dl className="top-facts">{facts.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>}
      {action && <div className="act">{action}</div>}
    </section>
  );
}

export function Section({ title, aside, reading, children }: Children & { title: string; aside?: React.ReactNode; reading?: boolean }) {
  return (
    <section className={reading ? "section reading" : "section"}>
      {(title || aside) && <header className="section-head">{title ? <h2>{title}</h2> : <span />}{aside}</header>}
      {children}
    </section>
  );
}

export const Split = ({ children }: Children) => <div className="split">{children}</div>;
export const Bar = ({ children }: Children) => <div className="bar">{children}</div>;
export const Count = ({ children }: Children) => <span className="count" aria-live="polite">{children}</span>;
export const Note = ({ reading, children }: Children & { reading?: boolean }) => <p className={reading ? "note reading" : "note"}>{children}</p>;
export const Notes = ({ items }: { items: string[] }) => <div className="notes">{items.map((item) => <Note key={item}>{item}</Note>)}</div>;
export const Aside = ({ children }: Children) => <span className="side-note">{children}</span>;
export const Paragraph = ({ children }: Children) => <p className="text-block">{children}</p>;
/** `calm` says something is off on purpose: nothing went wrong. */
export const Refusal = ({ calm, children }: Children & { calm?: boolean }) => (calm ? <p className="refusal" data-calm="true" role="note">{children}</p> : <p className="refusal" role="alert">{children}</p>);
export const Code = ({ children }: Children) => <code className="code">{children}</code>;
export const CodeBlock = ({ children }: Children) => <pre className="code-block" tabIndex={0}>{children}</pre>;
export const Key = ({ children }: Children) => <kbd className="key">{children}</kbd>;
export const Reading = ({ children }: Children) => <div className="reading">{children}</div>;
export const WideOnly = ({ children }: Children) => <span className="wide-only">{children}</span>;

export function Button({ kind, asChild, tip, round, ...props }: Omit<React.ComponentProps<"button">, "className"> & {
  kind?: "main" | "danger"; asChild?: boolean; tip?: string; round?: boolean;
}) {
  const Tag = asChild ? Slot.Root : "button";
  return <Tag type={asChild ? undefined : "button"} {...props} className="button" data-kind={kind} data-round={round} data-tip={tip} data-tip-always={tip ? true : undefined} />;
}
export const ButtonLink = ({ href, kind, tip, children }: Children & { href: string; kind?: "main"; tip?: string }) => (
  <Button kind={kind} tip={tip} asChild><Link href={href}>{children}</Link></Button>
);
export const More = ({ children, ...props }: Omit<React.ComponentProps<"button">, "className">) => <button type="button" className="more" {...props}>{children}</button>;
export function OutLink({ href, children }: Children & { href: string }) {
  return href.startsWith("http") ? <a className="link" href={href} target="_blank" rel="noreferrer">{children} ↗</a> : <Link className="link" href={href}>{children}</Link>;
}
export const TextButton = ({ children, ...props }: Omit<React.ComponentProps<"button">, "className">) => <button type="button" className="link" {...props}>{children}</button>;
const COPIED_MS = 1500;
export function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    window.setTimeout(() => setCopied(false), COPIED_MS);
  };
  return <TextButton onClick={() => void copy()}>{copied ? "Copied" : "Copy"}</TextButton>;
}

export function Notice({ tone, children, action }: Children & { tone: "error" | "waits" | "quiet"; action?: React.ReactNode }) {
  return <div className="notice" data-tone={tone} role={tone === "error" ? "alert" : "status"}><p>{children}</p>{action}</div>;
}
export function Empty({ title, children, action }: Children & { title: string; action?: React.ReactNode }) {
  return <section className="empty"><h2>{title}</h2><p>{children}</p>{action}</section>;
}

const BONES = [46, 62, 38, 54, 70, 42, 58, 50];
export function Loading() {
  return (
    <div className="bones" role="status" aria-label="Loading">
      <div className="bones-answer"><span className="bone" style={{ width: 280 }} /><span className="bone" style={{ width: "min(440px, 90%)" }} /></div>
      <Section title="">
        <table className="table"><tbody>
          {BONES.map((width) => <tr key={width}>{[width, 40, 30].map((share, index) => <td key={index}><span className="bone" style={{ width: `${share}%` }} /></td>)}</tr>)}
        </tbody></table>
      </Section>
    </div>
  );
}

/** Arrow keys move between the options, as in any list of tabs. */
function arrows(event: React.KeyboardEvent<HTMLElement>, items: string, choose: boolean) {
  const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
  const from = (event.target as HTMLElement).closest(items);
  if (!step || !from) return;
  const all = [...event.currentTarget.querySelectorAll<HTMLElement>(items)];
  const next = all[all.indexOf(from as HTMLElement) + step];
  if (!next) return;
  event.preventDefault();
  if (choose) next.click();
  next.focus();
}

export type Option = { value: string; label: string };
type Chooser = { label: string; value: string; options: Option[]; onChange: (value: string) => void };


export function Tabs({ label, value, options, onChange }: Chooser) {
  return (
    <div className="tabs" role="tablist" aria-label={label} onKeyDown={(event) => arrows(event, "[role=tab]", true)}>
      {options.map((option) => (
        <button key={option.value} type="button" role="tab" className="tab" aria-selected={option.value === value} tabIndex={option.value === value ? 0 : -1} onClick={() => onChange(option.value)}>{option.label}</button>
      ))}
    </div>
  );
}
/** The pages of one place. */
export const Places = ({ label, value, options }: { label: string; value: string; options: { value: string; label: string; href: string }[] }) => (
  <nav className="tabs" aria-label={label}>
    {options.map((option) => <Link key={option.value} className="tab" href={option.href} aria-current={option.value === value ? "page" : undefined}>{option.label}</Link>)}
  </nav>
);
/** Parts that follow each other, each with its own address. Those before the open one are done, and all of them once none is open. */
export function Parts({ label, value, options, hrefOf }: Omit<Chooser, "onChange"> & { hrefOf: (value: string) => string }) {
  const open = options.findIndex((option) => option.value === value);
  const at = open < 0 ? options.length : open;
  const box = useRef<HTMLElement>(null);
  useEffect(() => { box.current?.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest", inline: "center" }); }, [value]);
  return (
    <nav ref={box} className="tabs steps" aria-label={label}>
      {options.map((option, index) => <Link key={option.value} className="tab" href={hrefOf(option.value)} aria-current={index === at ? "step" : undefined}>{index < at && <Check size={14} aria-hidden />}{option.label}</Link>)}
    </nav>
  );
}
export type Pick = { value: string; label: string; note?: string; count?: number; off?: boolean };
export function Choices({ label, value, options, onChange }: { label: string; value: string; options: Pick[]; onChange: (value: string) => void }) {
  return (
    <div className="choices" role="radiogroup" aria-label={label}>
      {options.map((option) => (
        <label key={option.value}>
          <input className="radio" type="radio" name={label} value={option.value} checked={option.value === value} disabled={option.off} onChange={() => onChange(option.value)} />
          <span>{option.label}{option.note && <small>{option.note}</small>}</span>
          <span className="num quiet">{option.count !== undefined && countOf(option.count)}</span>
        </label>
      ))}
    </div>
  );
}
export function Switch({ id, label, value, options, onChange }: Chooser & { id?: string }) {
  return (
    <div id={id} className="switch" role="group" aria-label={label}>
      {options.map((option) => <button key={option.value} type="button" aria-pressed={option.value === value} onClick={() => onChange(option.value)}>{option.label}</button>)}
    </div>
  );
}
export function Kinds({ label, value, options, onChange }: Omit<Chooser, "options"> & { options: { value: string; label: string; count: string }[] }) {
  return (
    <div className="kinds" role="group" aria-label={label} onKeyDown={(event) => arrows(event, "button", false)}>
      {options.map((option) => (
        <button key={option.value} type="button" aria-pressed={option.value === value} onClick={() => onChange(option.value)}>
          {option.label}{" "}<span className="num">{option.count}</span>
        </button>
      ))}
    </div>
  );
}

function Picker({ label, value, options, onChange, disabled, help }: Chooser & { disabled?: boolean; help?: string }) {
  return (
    <span className="select">
      <select className="field" aria-label={label} aria-description={help} value={value} disabled={disabled} onChange={(event) => onChange(event.target.value)}>
        {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
      </select>
      <ChevronDown size={14} aria-hidden />
    </span>
  );
}
/** `help` says in one line what the setting does. */
export const Choice = (props: Chooser & { disabled?: boolean; help?: string }) => <div className="labelled"><span aria-hidden>{props.label}</span><Picker {...props} />{props.help && <span aria-hidden>{props.help}</span>}</div>;
export const Beside = ({ children }: Children) => <div className="beside">{children}</div>;
export { Picker };
export const Settings = ({ children }: Children) => <div className="settings">{children}</div>;
type Input = Omit<React.ComponentProps<"input">, "className">;
export const Field = ({ label, ...props }: Input & { label: string }) => <label className="labelled">{label}<input className="field" {...props} /></label>;
export const Area = ({ label, ...props }: Omit<React.ComponentProps<"textarea">, "className"> & { label: string }) => <label className="labelled">{label}<textarea className="field" {...props} /></label>;
/** A field as high as its text, for a call in JSON. */
export const LongField = (props: Omit<React.ComponentProps<"textarea">, "className" | "rows"> & { "aria-label": string }) => <textarea className="field long" rows={1} {...props} />;
export const PlainField = (props: Input & { "aria-label": string }) => <input className="field" {...props} />;
export const Search = (props: Input & { "aria-label": string }) => <input className="field search" type="search" {...props} />;

/** A table wider than the page scrolls sideways, and the keyboard can then reach it. */
function TableBox({ label, top, children }: Children & { label: string; top?: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  const [scrolls, setScrolls] = useState(false);
  useEffect(() => {
    const own = box.current!;
    const watcher = new ResizeObserver(() => setScrolls(own.scrollWidth > own.clientWidth + 1));
    watcher.observe(own);
    watcher.observe(own.firstElementChild!);
    return () => watcher.disconnect();
  }, []);
  return <div ref={box} className="table-box" data-top={top} {...(scrolls && { tabIndex: 0, role: "group", "aria-label": `${label}, scrolls sideways` })}>{children}</div>;
}

/** `width` in pixels, or any CSS width. One column has none and takes the rest. `least` is the smallest readable table. */
export type Column = { label: React.ReactNode; name?: string; width?: number | string; narrow?: number; end?: boolean; now?: boolean };
export function Table({ label, columns, pick, tall, top, talk, answers, trial, look, least = 720, children }: Children & {
  label: string; columns: Column[]; pick?: boolean; tall?: boolean; top?: boolean; talk?: boolean; answers?: boolean; trial?: boolean; look?: "checks" | "score" | "checks who" | "past" | "saved" | "ways" | "scores" | "prices" | "cards" | "trio" | "sums" | "keep" | "runs" | "against"; least?: number;
}) {
  return (
    <TableBox label={label} top={top}>
      <table className={["table", pick && "pick", answers && "answers", trial && "try", look].filter(Boolean).join(" ")} data-tall={tall} data-talk={talk} aria-label={label} style={{ "--table-least": `${least}px` } as React.CSSProperties} onKeyDown={pick ? (event) => arrows(event, "td:first-child :is(button, a)", false) : undefined}>
        <colgroup>{columns.map((column, index) => <col key={index} data-fits={column.narrow !== undefined} style={column.narrow === undefined ? { width: column.width } : ({ "--wide": `${column.width}px`, "--narrow": `${column.narrow}px` } as React.CSSProperties)} />)}</colgroup>
        <thead><tr>{columns.map((column, index) => <th key={index} scope="col" className={column.end ? "end" : column.now ? "now" : undefined}>{column.name ? <><span className="sr-only">{column.name}</span><span aria-hidden="true">{column.label}</span></> : column.label}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </TableBox>
  );
}
export const Row = ({ selected, total, aside, off, open, onPoint, children }: Children & { off?: boolean; selected?: boolean; total?: boolean; aside?: boolean; open?: boolean; onPoint?: () => void }) => (
  <tr aria-selected={selected} data-total={total} data-aside={aside} data-off={off || undefined} data-open={open || undefined} onPointerDown={onPoint}>{children}</tr>
);
/** `tip` shows the whole text when the cell cuts it. `onPick` repeats the choice of the first cell, for a cell whose content covers it. */
export function Cell({ name, none, end, num, now, tone, strong, wrap, tip, always, span, onPick, children }: Children & {
  /** Named on a phone, where the table has no header. `none` hides an empty value there. */
  name?: string; none?: boolean;
  end?: boolean; now?: boolean; wrap?: boolean; onPick?: () => void; num?: boolean; tone?: "quiet" | "soft" | "right"; strong?: boolean; tip?: string; always?: boolean; span?: number;
}) {
  const look = [end && "end", num && "num", now && "now", tone, strong && "strong", wrap && "wrap"].filter(Boolean).join(" ");
  return <td className={look || undefined} data-tip={tip} data-tip-always={always} data-name={name} data-none={none || undefined} colSpan={span} data-picks={onPick ? true : undefined} onClick={onPick}>{children}</td>;
}
export const NoRow = ({ span, children }: Children & { span: number }) => <tr><td className="none" colSpan={span}>{children}</td></tr>;
export function PickCell({ note, strong, onPick, href, before, children }: Children & { note?: string; strong?: boolean; onPick?: () => void; href?: string; before?: React.ReactNode }) {
  return (
    <td className={strong ? "strong" : undefined}>
      {before}{href ? <Link href={href}>{children}</Link> : onPick ? <button type="button" onClick={onPick}>{children}</button> : children}
      {note && <Aside>{note}</Aside>}
    </td>
  );
}
export function RadioCell({ group, value, checked, disabled, note, onPick, children }: Children & {
  group: string; value: string; checked: boolean; disabled?: boolean; note?: string; onPick: () => void;
}) {
  return (
    <td>
      <label><input type="radio" className="radio" name={group} value={value} checked={checked} disabled={disabled} onChange={onPick} />{children}</label>
      {note && <Aside>{note}</Aside>}
    </td>
  );
}

export function BoxCell({ checked, disabled, note, onChange, children }: Children & { checked: boolean; disabled?: boolean; note?: string; onChange?: (on: boolean) => void }) {
  return <td><label><input type="checkbox" className="box" checked={checked} disabled={disabled} onChange={(event) => onChange?.(event.target.checked)} />{children}{note && <span className="quiet">{note}</span>}</label></td>;
}

export const Emojis = ({ text }: { text: string }) => pieces(text).map((piece, index) => <Fragment key={index}>{piece.dark ? <span className="dark-emoji">{piece.text}</span> : piece.text}</Fragment>);

/** An answer in emoji, or in quiet text as soon as it holds a word. Other use cases answer in words. */
export function Reply({ children }: { children: string }) {
  const { short } = useCase();
  if (!children) return <span className="quiet">Empty answer</span>;
  return <span className={!short ? undefined : hasWords(children) ? "quiet" : "emoji"}><Emojis text={children} /></span>;
}
export const BubbleCell = ({ children }: { children: string }) => <Cell tip={children}><span className="bubble"><Emojis text={children} /></span></Cell>;
export const Turning = () => <span className="mark-turn" aria-hidden />;
export const ReplyCell = ({ children }: { children: string }) => <Cell tip={children}><Reply>{children}</Reply></Cell>;
/** The start of a long text, on a few lines. The whole of it comes on hover. */
export const LongCell = ({ quiet, children }: { quiet?: boolean; children: string }) => <Cell tone={quiet ? "quiet" : undefined} wrap tip={children}><div className="clamped">{children}</div></Cell>;
export type Turn = { role: string; content: string };
/** The last message, after the earlier ones in grey. A result says so, because no person wrote it. */
export function MessageCell({ history = [], speaker, children }: { history?: Turn[]; speaker?: Speaker; children: string }) {
  const before = history.map((turn) => turn.content).join(" ");
  return (
    <Cell tip={[...history.map((turn) => turn.content), children].join("\n")}>
      <div className="message">{before && <span className="quiet"><Emojis text={before} /></span>}<span>{speaker === "tool" && <span className="quiet">Result </span>}<Emojis text={children} /></span></div>
    </Cell>
  );
}

type Example = { history?: Turn[]; learned?: number[]; speaker?: Speaker; answer: string };
/** An example's message and answer. When it teaches several answers, the first one and how many. */
export function ExampleCells({ history = [], learned = [], speaker, answer, onOpen, children }: Example & { onOpen?: () => void; children: string }) {
  const { before, message, by, first } = firstTaught({ history, learned, speaker, answer, message: children });
  if (learned.length === 0) return <><MessageCell history={history} speaker={speaker}>{children}</MessageCell><ReplyCell>{answer}</ReplyCell></>;
  return (
    <>
      <MessageCell history={before} speaker={by}>{message}</MessageCell>
      <Cell>{onOpen ? <button type="button" className="link" onClick={onOpen}>{plural(learned.length + 1, "answer")}</button> : <span className="quiet">{plural(learned.length + 1, "answer")}</span>} <Reply>{first}</Reply></Cell>
    </>
  );
}

/** A whole example, in order. The answers that it teaches are outlined. */
export function WholeExample({ history = [], learned = [], speaker, answer, children }: Example & { children: string }) {
  const turns = [...history.map((turn, place) => ({ ...turn, taught: learned.includes(place) })), { role: speaker ?? "user", content: children, taught: false }, { role: "assistant", content: answer, taught: true }];
  return <div className="turns" data-whole>{turns.map((turn, index) => <div key={index} className="turn" data-by={turn.role === "assistant" ? "shop" : "customer"} data-learn={turn.taught || undefined}><span className="sr-only">{turn.role === "assistant" ? (turn.taught ? "Answer, learned" : "Answer") : turn.role === "tool" ? "Tool" : "Message"}</span><p>{turn.content}</p></div>)}</div>;
}

/** Two scores on one line, each as a dot on its 95% range. */
export function Pair({ label, scores }: { label: string; scores: { value: number; low: number; high: number; own: boolean }[] }) {
  const at = (share: number) => `${(share * 100).toFixed(1)}%`;
  return (
    <div className="plot" data-tight="true" role="img" aria-label={label} data-tip={label} data-tip-always>
      {scores.map(({ value, low, high, own }) => (
        <Fragment key={String(own)}>
          <i data-own={own} style={{ left: `min(${at(low)}, ${at(value)} - 7px)`, right: `min(${at(1 - high)}, ${at(1 - value)} - 7px)` }} /><b data-own={own} style={{ left: at(value) }} />
        </Fragment>
      ))}
    </div>
  );
}

/** A score as a dot on its 95% range. The tall line marks the best score of the table. */
export function Plot({ value, low, high, best, own, tight }: { value: number; low: number; high: number; best: number; own?: boolean; tight?: boolean }) {
  const range = `95% range, ${percent(low)} to ${percent(high)}`;
  const at = (share: number) => `${(share * 100).toFixed(1)}%`;
  return (
    <div className="plot" data-own={own} data-tight={tight} role="img" aria-label={range} data-tip={range} data-tip-always>
      <u style={{ left: at(best) }} /><i style={{ left: at(low), right: at(1 - high) }} /><b style={{ left: at(value) }} />
    </div>
  );
}
export const PlotWait = ({ best, children }: Children & { best: number }) => <div className="plot plot-wait"><u style={{ left: `${best * 100}%` }} />{children}</div>;
export const Axis = () => <span className="axis num" aria-hidden><span style={{ left: 0 }}>0</span><span style={{ left: "50%" }}>50</span><span style={{ left: "100%" }}>100</span></span>;

export function Progress({ label, done, held = 0 }: { label: string; done: number; held?: number }) {
  const width = (value: number) => `${Math.min(100, Math.max(0, value * 100))}%`;
  return (
    <div className="progress" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(Math.min(1, done) * 100)}>
      <div style={{ width: width(done) }} />
      {held > 0 && <div data-held="true" style={{ width: width(held) }} />}
    </div>
  );
}

export function Facts({ items, line }: { items: [string, React.ReactNode][]; line?: boolean }) {
  return (
    <dl className={line ? "facts-line" : "facts-grid"}>
      {items.map(([name, value]) => line ? <div key={name}><dt>{name}</dt><dd>{value}</dd></div> : <Fragment key={name}><dt>{name}</dt><dd>{value}</dd></Fragment>)}
    </dl>
  );
}
export function Fold({ title, open, children }: Children & { title: string; open?: boolean }) {
  return (
    <details className="fold" open={open}>
      <summary><ChevronRight size={14} aria-hidden />{title}</summary>
      <div className="fold-body">{children}</div>
    </details>
  );
}

/** Groups of settings: one line each, with the value in words, and the settings themselves when it opens. */
export const Groups = ({ children }: Children) => <div className="groups">{children}</div>;
export function Group({ title, value, changed, open, children }: Children & { title: string; value: string; changed: boolean; open?: boolean }) {
  return (
    <details className="group" data-changed={changed} open={open}>
      <summary><span>{title}</span><span>{value}</span><ChevronRight size={14} aria-hidden /></summary>
      <div className="group-body">{children}</div>
    </details>
  );
}
export const PlainButton = ({ children, ...props }: Omit<React.ComponentProps<"button">, "className">) => <button type="button" className="plain" {...props}>{children}</button>;

export function Confirm({ title, children, action, keep, danger, trigger, onConfirm }: Children & {
  title: string; action: string; keep: string; danger?: boolean; trigger: React.ReactNode; onConfirm: () => void;
}) {
  return (
    <AlertDialog.Root>
      <AlertDialog.Trigger asChild>{trigger}</AlertDialog.Trigger>
      <AlertDialog.Portal>
        <AlertDialog.Overlay className="veil" />
        <AlertDialog.Content className="dialog">
          <AlertDialog.Title>{title}</AlertDialog.Title>
          <AlertDialog.Description>{children}</AlertDialog.Description>
          <div className="dialog-actions">
            <AlertDialog.Cancel asChild><Button>{keep}</Button></AlertDialog.Cancel>
            <AlertDialog.Action asChild><Button kind={danger ? "danger" : "main"} onClick={onConfirm}>{action}</Button></AlertDialog.Action>
          </div>
        </AlertDialog.Content>
      </AlertDialog.Portal>
    </AlertDialog.Root>
  );
}
