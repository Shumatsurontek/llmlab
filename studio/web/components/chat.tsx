"use client";

import { useState } from "react";
import { Bar, BubbleCell, Button, Cell, More, NoRow, Note, PlainField, ReplyCell, Row, Section, Table, TextButton } from "@/components/kit";
import { messageOf, post } from "@/lib/api";
import { speed } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Baseline, Variant } from "@/lib/types";

type Answer = { answer?: string; problems?: string[]; seconds?: number; error?: string };
type Turn = { id: number; question: string; replies: Partial<Record<Variant, Answer>> };

const MOST_TURNS = 20;
const SUGGESTIONS = ["Did you sleep well?", "Raconte-moi un voyage en Italie", "What is 17 + 25?"];

function Answered({ reply }: { reply: Answer | undefined }) {
  if (!reply) return <Cell tone="quiet">Writing…</Cell>;
  if (reply.error) return <Cell tone="quiet" tip={reply.error}>{reply.error}</Cell>;
  return <ReplyCell>{reply.answer ?? ""}</ReplyCell>;
}

/** The same message to the original and to the trained model. Models answer one after the other, on this Mac. */
export function Chat({ id, loop, name, best, note }: { id: string; loop: number; name: string; best: Baseline | undefined; note: string }) {
  const { studio } = useStudio();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [withBest, setWithBest] = useState(false);
  const [busy, setBusy] = useState(false);
  const rival = best && best !== "original" ? best : undefined;
  const shown: Variant[] = withBest && rival ? ["original", rival, "trained"] : ["original", "trained"];
  const names: Partial<Record<Variant, string>> = { ...studio?.variants, original: "Original", trained: name, ...(rival ? { [rival]: "Best prompt" } : {}) };

  const answer = (turn: Turn, variant: Variant) =>
    post<Answer>(`/pipelines/${id}/chat`, { loop, variant, question: turn.question })
      .catch((problem): Answer => ({ error: messageOf(problem) }))
      .then((reply) => setTurns((known) => known.map((entry) => (entry.id === turn.id ? { ...entry, replies: { ...entry.replies, [variant]: reply } } : entry))));
  const ask = async (text: string) => {
    if (!text.trim() || busy) return;
    const turn: Turn = { id: Date.now(), question: text.trim(), replies: {} };
    setTurns((known) => [...known, turn].slice(-MOST_TURNS));
    setQuestion("");
    setBusy(true);
    for (const variant of [...shown].reverse()) await answer(turn, variant);
    setBusy(false);
  };
  const toggle = async () => {
    setWithBest(!withBest);
    if (withBest || !rival) return;
    setBusy(true);
    for (const turn of turns) if (!turn.replies[rival]) await answer(turn, rival);
    setBusy(false);
  };
  const last = turns.at(-1);
  const times = last && shown.filter((variant) => last.replies[variant]?.seconds !== undefined).map((variant) => `${names[variant]} ${speed(last.replies[variant]!.seconds!)}`);
  return (
    <Section title="Try it next to the original" aside={<Bar>{rival && <More onClick={() => void toggle()} disabled={busy}>{withBest ? "Hide the best prompt" : "Add the best prompt"}</More>}{turns.length > 0 && <More onClick={() => setTurns([])}>Clear</More>}</Bar>}>
      <div aria-live="polite">
        <Table label="Conversation" talk least={560} columns={[{ label: "Message" }, { label: "Original", width: withBest ? "28%" : "36%" }, ...(withBest && rival ? [{ label: "Best prompt", width: "17%" }] : []), { label: name, width: "17%" }]}>
          {turns.map((turn) => <Row key={turn.id}><BubbleCell>{turn.question}</BubbleCell>{shown.map((variant) => <Answered key={variant} reply={turn.replies[variant]} />)}</Row>)}
          {turns.length === 0 && (
            <NoRow span={shown.length + 1}>
              Both models get the same message, so you can see what training changed. Try {SUGGESTIONS.map((text, index) => <span key={text}>{index > 0 && (index === SUGGESTIONS.length - 1 ? " or " : ", ")}<TextButton onClick={() => void ask(text)}>{text}</TextButton></span>)}
            </NoRow>
          )}
        </Table>
      </div>
      <form className="ask" onSubmit={(event) => { event.preventDefault(); void ask(question); }}>
        <PlainField aria-label="Message" placeholder="Write a message" autoComplete="off" value={question} maxLength={500} onChange={(event) => setQuestion(event.target.value)} />
        <Button type="submit" disabled={busy || !question.trim()}>{withBest ? "Ask all three" : "Ask both"}</Button>
      </form>
      {times && times.length > 0 ? <Note>Last answer: {times.join(", ")}.</Note> : note && <Note>{note}</Note>}
    </Section>
  );
}
