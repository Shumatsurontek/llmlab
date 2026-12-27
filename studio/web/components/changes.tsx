"use client";

import { useState } from "react";
import { Button, ButtonLink, Cell, Fold, Notice, ReplyCell, Row, Table } from "@/components/kit";
import { AskBox, Facts, fullOf, Steps } from "@/components/saphira";
import { Squirrel } from "@/components/squirrel";
import type { Changing } from "@/lib/changes";
import { count, upper, usd } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import { useTalk } from "@/lib/talk";
import type { Change, Said } from "@/lib/types";

const EXAMPLE = "Keep at most 200 examples of each type";
const KINDS_SHOWN = 12;
const examples = (amount: number) => `${count(amount)} ${amount === 1 ? "example" : "examples"}`;
const sentence = (text: string) => (/[.!?]$/.test(text) ? text : `${text}.`);

/** Only the side of an example that changes. */
function becomes(before: Said, after: Said): { from: string; to: string } {
  const [message, answer] = [before.message !== after.message, before.answer !== after.answer];
  if (message && answer) return { from: `${before.message}\n${before.answer}`, to: `${after.message}\n${after.answer}` };
  return message ? { from: before.message, to: after.message } : { from: before.answer, to: after.answer };
}

/** What a change would do, in one sentence. */
function outcome({ changed, removed }: { changed: number; removed: number }): string {
  if (changed === 0) return `${examples(removed)} would be left out.`;
  if (removed === 0) return `${examples(changed)} would change.`;
  return `${examples(changed)} would change, and ${count(removed)} would be left out.`;
}

function Proposal({ change, changing, topics }: { change: Change; changing: Changing; topics: Record<string, string> }) {
  const { preview, new_examples: more, focus, note } = change;
  const nothing = preview !== null && preview.changed + preview.removed === 0;
  const all = preview !== null && preview.left === 0;
  const moved = preview?.kinds.filter((kind) => kind.after !== kind.before) ?? [];
  const drop = <Button disabled={changing.busy} onClick={() => void changing.act(`/${change.id}/stop`)}>{preview && !nothing && !all ? "Don't change them" : "Close"}</Button>;
  const written = more > 0 && <ButtonLink kind={preview && !nothing ? undefined : "main"} href={`/new/?${new URLSearchParams({ examples: String(more), focus })}`}>Write {examples(more)}</ButtonLink>;
  if (!preview) return (
    <>
      <p className="lead">{more > 0 ? "This needs new examples." : note || "I found no change to make."}</p>
      {more > 0 && note && <p>{note}</p>}
      {more > 0 && <p>Claude can write {count(more)} about: {sentence(focus)} The form opens filled in, with its price. Nothing starts.</p>}
      <div className="buttons">{written}{drop}</div>
    </>
  );
  return (
    <>
      <p className="lead">{nothing ? "No example matches." : all ? "This would leave no example." : outcome(preview)}</p>
      <Facts rows={[
        ...change.steps.map((step, index) => ({ title: change.steps.length === 1 ? "Change" : `Step ${index + 1}`, value: "", text: sentence(step) })),
        ...(nothing || all ? [] : [{ title: "After", value: "", text: `${count(preview.left)} examples instead of ${count(preview.total)}.`.replace(/^(.*) examples instead of \1\.$/, "$1 examples, as now.") }]),
        ...(!nothing && !all && preview.aside.after !== preview.aside.before ? [{ title: "Kept aside", value: "", text: `${count(preview.aside.after)} messages kept aside instead of ${count(preview.aside.before)}. They tell the training when to stop.` }] : []),
        ...(preview.broken > 0 ? [{ title: "Check", value: "", text: `${examples(preview.broken)} would no longer pass the automatic checks, and would stay out of training until you correct them.` }] : []),
        ...(preview.checked_again > 0 ? [{ title: "Meaning", value: "", text: `The message of ${examples(preview.checked_again)} would change, so its answer has to be checked again.` }] : []),
        ...(note ? [{ title: "Note", value: "", text: note }] : []),
      ]} />
      {!nothing && !all && (
        <Table label="Some of these examples" least={0} columns={preview.changed === 0 ? [{ label: "Left out" }, { label: "Answer", width: "34%" }] : [{ label: "Now" }, { label: "After", width: "46%" }]}>
          {preview.samples.map(({ before, after }, index) => {
            if (preview.changed === 0) return <Row key={index}><Cell tip={before.message}>{before.message}</Cell><ReplyCell>{before.answer}</ReplyCell></Row>;
            const { from, to } = after ? becomes(before, after) : { from: before.message, to: "" };
            return <Row key={index}><Cell tip={from}>{from}</Cell><Cell tone={after ? undefined : "quiet"} tip={to || undefined}>{after ? to || "Empty" : "Left out"}</Cell></Row>;
          })}
        </Table>
      )}
      {moved.length > 0 && !all && (
        <Fold title={`${count(moved.length)} ${moved.length === 1 ? "type gets" : "types get"} smaller`}>
          <Table label="Examples of each type" least={0} columns={[{ label: "Type" }, { label: "Now", width: 88, end: true }, { label: "After", width: 88, end: true }]}>
            {moved.slice(0, KINDS_SHOWN).map((kind) => <Row key={kind.name}><Cell>{topics[kind.name] ?? (kind.name || "Not given")}</Cell><Cell end num>{count(kind.before)}</Cell><Cell end num>{count(kind.after)}</Cell></Row>)}
          </Table>
          {moved.length > KINDS_SHOWN && <p className="quiet">And {count(moved.length - KINDS_SHOWN)} more types.</p>}
        </Fold>
      )}
      <div className="buttons">
        {!nothing && !all && <Button kind="main" disabled={changing.busy} onClick={() => void changing.act(`/${change.id}/apply`, { sha: preview.sha })}>{preview.changed === 0 ? `Leave out ${examples(preview.removed)}` : `Change ${examples(preview.changed + preview.removed)}`}</Button>}
        {drop}{written}
        {!nothing && !all && <span className="quiet">You can undo it</span>}
      </div>
    </>
  );
}

const TOLD: Partial<Record<Change["state"], string>> = { failed: "Claude proposed no change.", stopped: "You stopped Claude." };
function Exchange({ change, changing, topics }: { change: Change; changing: Changing; topics: Record<string, string> }) {
  const { studio } = useStudio();
  const { reading, error } = changing;
  const step = { title: "Read your sentence", place: studio?.writer === "claude" ? "claude" as const : "mac" as const, seconds: change.seconds, cost_usd: change.cost_usd };
  return (
    <div className="exchange">
      {change.said && <p className="you">{change.said}</p>}
      <section className="her" aria-label="Saphira" aria-live="polite">
        <Squirrel size={24} state={reading ? "thinking" : "done"} />
        <div>
          {change.said && <Steps looked={reading ? [] : [step]} open={reading} />}
          {reading && <div className="buttons"><Button onClick={() => void changing.act(`/${change.id}/stop`)}>Stop</Button></div>}
          {TOLD[change.state] && <><p className="lead">{TOLD[change.state]}</p><p>{change.state === "failed" && `${sentence(change.error)} `}{change.cost_usd > 0 ? `It counts for ${usd(change.cost_usd)}.` : "Nothing was paid."} No example changed.</p></>}
          {change.state === "proposed" && <Proposal key={change.id} change={change} changing={changing} topics={topics} />}
          {error && <p className="refusal" role="alert">{error}</p>}
        </div>
      </section>
    </div>
  );
}

/** Says what leaves the Mac before the click that sends it. */
export function Changes({ changing, topics, start }: { changing: Changing; topics: Record<string, string>; start: string }) {
  const { studio, off } = useStudio();
  const { model, cost, full } = useTalk();
  const [said, setSaid] = useState(start);
  const { data, now, reading, error, busy } = changing;
  if (!studio || !data) return null;
  const real = studio.writer === "claude";
  const send = async () => { if (await changing.act("", { said, model, max_usd: cost })) setSaid(""); };
  const [last, ...earlier] = data.applied;
  return (
    <div className="changes">
      {last && !now && (
        <Notice tone="quiet" action={<Button disabled={busy} onClick={() => void changing.act(`/${last.id}/undo`)}>Undo</Button>}>
          {upper(examples(last.touched))} changed or left out. {last.steps.map(sentence).join(" ")}
        </Notice>
      )}
      {now && <Exchange change={now} changing={changing} topics={topics} />}
      <div className="composer" data-still>
        <AskBox
          name="Change the examples" label={EXAMPLE} button="Show me" value={said} onChange={setSaid} onSubmit={() => void send()} working={reading} onStop={() => now && void changing.act(`/${now.id}/stop`)}
          ready={!full && !off && !busy} refusal={(!now && error) || (full ? fullOf(studio.claude) : "")} cost={cost} focus={start !== ""}
        />
        <p className="ledger centred">{!real ? "Simulated: nothing is sent" : data.private ? "Only your sentence and the number of examples go to Anthropic" : "Your sentence, the goal, the types and 8 examples go to Anthropic"}</p>
      </div>
      {earlier.length > 0 && <Fold title={`${count(earlier.length)} earlier ${earlier.length === 1 ? "change" : "changes"}`}><Facts rows={earlier.map((change) => ({ title: examples(change.touched), value: "", text: change.steps.map(sentence).join(" ") }))} /></Fold>}
    </div>
  );
}
