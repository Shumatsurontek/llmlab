"use client";

import { ChevronRight } from "lucide-react";
import { useRouter } from "next/navigation";
import { Fragment, useEffect, useState } from "react";
import { Answer, Button, Loading, Notice, TextButton } from "@/components/kit";
import { messageOf, post } from "@/lib/api";
import { between, count, lasts, minutes, percent, plural, upper } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Goal, Goals as Told } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";
import { leftSaid } from "@/lib/worth";

const FOLLOW_MS = 2_000;
const COLUMNS = ["Goal", "Now", "Close models reached", "Training here"];
const busyOf = ({ start }: Goal) => start.status === "waiting" || start.status === "running";
const span = ([low, high]: [number, number], unit: string) => { const [a, b] = [Math.round(low * 100), Math.round(high * 100)]; return `${a === b ? a : `${a} to ${b}`}${unit}`; };

function Now({ goal, off, onMeasure, onStop }: { goal: Goal; off: boolean; onMeasure: () => void; onStop: () => void }) {
  const { start, trained } = goal;
  if (trained?.before === null) return <><b className="num">{percent(trained.after)}</b><span className="quiet">Not yet compared with the best prompt</span></>;
  if (trained) return <><b className="num">{percent(trained.after)}</b><span className="quiet">Best prompt: {percent(trained.before)}{trained.chosen_on === "test" && ", chosen on the test"}</span></>;
  if (busyOf(goal)) return <><span role="status">{start.phase || (start.status === "waiting" ? "Waiting for this Mac" : "Starting")}</span>{start.status === "running" && <span className="quiet">{upper(leftSaid(start))}</span>}<TextButton onClick={onStop}>Stop</TextButton></>;
  const again = start.now === null || start.old || start.status === "stopped";
  const file = start.to_make && `First, a file of ${start.to_make.file_gb.toFixed(1)} GB is made${start.to_make.download_gb > 0 ? `, from ${start.to_make.download_gb.toFixed(1)} GB to download` : ""}.`;
  return (
    <>
      {start.now ? <><b className="num">{percent(start.now.score)}</b><span className="quiet">Best prompt, on {count(start.now.messages)} messages kept aside</span></> : <span className="quiet">Not measured</span>}
      {again && <Button disabled={off || start.cannot !== ""} onClick={onMeasure}>{start.now ? "Measure again" : "Measure"}</Button>}
      {again && !start.cannot && <span className="quiet">{upper(lasts(start.estimate))}, free</span>}
      {again && (start.cannot || file) && <span className="quiet">{start.cannot || file}</span>}
      {start.status === "stopped" && start.reason && <span className="lost">{start.reason}</span>}
    </>
  );
}

/** From 0 to 100: what close models reached, and where this one is. */
function Reached({ goal, name }: { goal: Goal; name: string }) {
  const { low, high, trained, start } = goal;
  const at = trained?.after ?? start.now?.score;
  const place = (share: number) => `${(share * 100).toFixed(1)}%`;
  const [from, to] = trained && trained.before !== null ? [Math.min(trained.before, trained.after), Math.max(trained.before, trained.after)] : [0, 0];
  return (
    <>
      <span><b className="num">{span([low, high], "%")}</b> <a className="link" href={goal.link} target="_blank" rel="noreferrer">{goal.who}</a></span>
      <span className="reach" role="img" aria-label={`Close models: ${span([low, high], "%")}.${at === undefined ? "" : ` ${name}: ${percent(at)}.`}`}>
        <i style={{ left: place(low), right: place(1 - high) }} />
        {trained && trained.before !== null && <s style={{ left: place(from), right: place(1 - to) }} />}
        {at !== undefined && <b style={{ left: place(at) }} />}
      </span>
      <span className="quiet num">On {count(goal.published_questions)} questions, {count(goal.questions)} here</span>
      {goal.warning && <span className="why">{goal.warning}</span>}
    </>
  );
}

function Lines({ goal, name, open, off, onOpen, onMeasure, onStop, onTrain, onSee }: {
  goal: Goal; name: string; open: boolean; off: boolean; onOpen: () => void; onMeasure: () => void; onStop: () => void; onTrain: () => void; onSee: () => void;
}) {
  const { training } = goal;
  const facts: [string, string][] = [...goal.more, ["Smallest gain", `A gain under ${span(goal.smallest_gain, " points")} can go unseen here.`], ["First run", `${plural(training.examples, "example")}, read ${goal.epochs === 1 ? "once" : `${goal.epochs} times`}. After the training, its first scores take ${between(training.first_scores)} on this Mac. The best prompt is then chosen on messages kept aside, and scored: ${between(training.other_prompts)}, and you can stop. The scores of the next versions take ${between(training.later_scores)}.`]];
  const cells = [
    <Now key="now" goal={goal} off={off} onMeasure={onMeasure} onStop={onStop} />,
    <Reached key="reached" goal={goal} name={name} />,
    <Fragment key="time">{minutes(training.seconds)}, free</Fragment>,
  ];
  return (
    <>
      <tr>
        <td><button type="button" className="goal-name" aria-expanded={open} onClick={onOpen}>{goal.name}<ChevronRight size={14} aria-hidden /></button><span className="quiet">{goal.says}</span><span className="quiet num">{goal.test}, {count(goal.questions)} questions</span></td>
        {cells.map((cell, index) => <td key={COLUMNS[index + 1]} data-name={COLUMNS[index + 1]}>{cell}</td>)}
        <td><div className="goal-act">{goal.trained && <TextButton onClick={onSee}>See version {goal.trained.version}</TextButton>}<Button disabled={off} onClick={onTrain}>{goal.trained ? "Train again" : "Train for this"}</Button></div></td>
      </tr>
      {open && <tr className="goal-more"><td colSpan={COLUMNS.length + 1}><dl>{facts.map(([title, text]) => <div key={title}><dt>{title}</dt><dd>{text}</dd></div>)}</dl></td></tr>}
    </>
  );
}

/** What this model could be trained for. A score is measured or absent, and the person always decides. */
export function Goals({ model }: { model: string }) {
  const { off, choose, reload: readStudio } = useStudio();
  const router = useRouter();
  const { data, error, reload } = useLoaded<Told>(`/goals?model=${encodeURIComponent(model)}`);
  const [open, setOpen] = useState("");
  const [failed, setFailed] = useState("");
  const busy = data?.goals.some(busyOf) ?? false;
  useEffect(() => {
    if (!busy || off) return;
    const timer = window.setInterval(() => void reload(), FOLLOW_MS);
    return () => window.clearInterval(timer);
  }, [busy, off, reload]);
  if (!data) return error ? <Notice tone="error" action={<Button onClick={() => void reload()}>Try again</Button>}>{error}</Notice> : <Loading />;
  const act = async (path: string, body: object, then: () => Promise<void>) => {
    setFailed("");
    try {
      await post(path, body);
      await then();
    } catch (problem) {
      setFailed(messageOf(problem));
    }
  };
  const go = (goal: Goal, path: string) => { choose(goal.id); router.push(path); };
  return (
    <>
      <Answer title={data.title}>{data.line}</Answer>
      {(failed || error) && <Notice tone="error">{failed || error}</Notice>}
      <div className="goals">
        <table className="table goal-table" aria-label="Goals">
          <colgroup>{[...COLUMNS, ""].map((name) => <col key={name} />)}</colgroup>
          <thead><tr>{COLUMNS.map((name) => <th key={name} scope="col">{name}</th>)}<th scope="col"><span className="sr-only">Action</span></th></tr></thead>
          <tbody>
            {data.goals.map((goal) => (
              <Lines
                key={goal.id} goal={goal} name={data.name} off={off} open={open === goal.id} onOpen={() => setOpen(open === goal.id ? "" : goal.id)}
                onMeasure={() => void act(`/goals/${goal.id}/measure`, { model }, reload)}
                onStop={() => void act(`/projects/${goal.id}/prompts/stop`, { model }, reload)}
                onTrain={() => void act(`/goals/${goal.id}/examples`, {}, async () => { await readStudio(); go(goal, `/new/?model=${encodeURIComponent(model)}&epochs=${goal.epochs}`); })}
                onSee={() => go(goal, "/benchmark/")}
              />
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
