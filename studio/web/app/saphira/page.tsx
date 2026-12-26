"use client";

import { Button, Loading, Notice } from "@/components/kit";
import { Messages } from "@/components/page";
import { Composer, Thread } from "@/components/saphira";
import { Squirrel } from "@/components/squirrel";
import { leadOf } from "@/components/benchmark";
import { day, usd } from "@/lib/format";
import { useBenchmark, useStudio } from "@/lib/studio-context";
import { useTalk } from "@/lib/talk";

export default function SaphiraPage() {
  const { studio, off } = useStudio();
  const { data } = useBenchmark();
  const { talk, ready, error, cost, open, write } = useTalk();
  const lead = data ? leadOf(data, data.main_test).lead : undefined;
  const starts = [
    lead ? { question: `What did version ${lead.version} gain?`, label: `Read the result of version ${lead.version} with me` } : { question: "Is a good prompt enough for this use case, or should I train a model?", label: "Decide whether to train at all" },
    { question: "Which settings should I choose for the next run, and why?", label: "Choose the settings of the next run" },
    { question: "How are the answers scored, and how far can I trust the score?", label: "Understand how answers are scored" },
  ];
  const pick = (question: string) => { write(question); document.querySelector<HTMLTextAreaElement>(".composer textarea")?.focus(); };
  const started = talk.turns.length > 0;
  return (
    <div className="talk">
      <div className="head"><h1 tabIndex={-1}>Saphira</h1>{started && <Button onClick={() => open(null)}>New conversation</Button>}</div>
      <Messages />
      {!studio || !ready ? (!off && (error ? <Notice tone="error">{error}</Notice> : <Loading />)) : started ? <><Thread /><Composer label="Reply" ledger /></> : (
        <div className="hello">
          <Squirrel size={56} />
          <h2>What should your model learn to do?</h2>
          <Composer label="Ask about your versions, scores or settings" ledger focus />
          <div className="starts">{starts.map(({ question, label }) => <button key={question} type="button" onClick={() => pick(question)}><span>{label}</span><span>{studio.writer === "claude" ? `up to ${usd(cost)}` : "simulated"}</span></button>)}</div>
          {talk.earlier.length > 0 && (
            <div className="earlier">
              <h3>Earlier conversations</h3>
              {talk.earlier.map((entry) => <button key={entry.id} type="button" onClick={() => open(entry.id)}><span>{entry.question}</span><span className="quiet">{day(entry.last_at)}</span></button>)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
