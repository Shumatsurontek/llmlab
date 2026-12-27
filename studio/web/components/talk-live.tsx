"use client";

import Link from "next/link";
import { Popover } from "radix-ui";
import { memo, useCallback, useEffect, useRef, useState } from "react";
import { Glyph } from "@/components/glyph";
import { Button, ButtonLink, Loading, Notice } from "@/components/kit";
import { Messages } from "@/components/page";
import { Spoken } from "@/components/spoken";
import { Animal, type AnimalName } from "@/components/squirrel";
import { messageOf, post } from "@/lib/api";
import { inOneLine, isFar, isLive, isWhole, NEAR_THE_LIMIT, pieces, played, shownAt, speakerOf, steeringOf, triesOf } from "@/lib/conversation";
import { day, plural } from "@/lib/format";
import { threadOf } from "@/lib/gather";
import type { Conversation, OldSwarm, Steered, TalkAgent, TalkMessage } from "@/lib/types";
import { useClock } from "@/lib/use-conversation";
import { useLoaded } from "@/lib/use-loaded";

const BOTTOM = 80;
const SEATS: AnimalName[] = ["owl", "hare", "bird", "hedgehog"];
type Said = TalkMessage & Steered;

const Dots = () => <p className="dots" role="img" aria-label="is writing"><i /><i /><i /></p>;

function Steering({ message, agents }: { message: Said; agents: TalkAgent[] }) {
  const { told, turn, refused } = steeringOf(message, agents);
  return (
    <div className="steered">
      {told && <p>{told}</p>}{turn && <p>{turn}</p>}
      <p>{refused.length === 0 ? "No try was refused." : `${plural(refused.length, "try", "tries")} refused:`}</p>
      {refused.length > 0 && <ul>{refused.map((one, index) => <li key={index}>{one.why}{one.text && <>: “{one.text}”</>}</li>)}</ul>}
    </div>
  );
}

const Moved = ({ agent, joined }: { agent: TalkAgent; joined: boolean }) => <li className="came"><Animal name={agent.animal} color={agent.color} size={20} /><span>{agent.name} {joined ? "joined" : "left"}</span></li>;

type Line = { message: Said; answered: Said | undefined; agents: TalkAgent[]; shown: number };
/** One message, with as many of its words as have been shown. */
const Message = memo(function Message({ message, answered, agents, shown }: Line) {
  const [open, setOpen] = useState(false);
  const agent = agents[message.seat]!;
  const all = pieces(agent.way, message.text);
  const whole = shown >= all.length;
  const far = isFar(message) && answered !== undefined;
  const looped = message.ending === "looped" && whole;
  const some = all.slice(0, shown);
  const tries = triesOf(message, agents);
  const note = [message.to !== null && !far && `to ${agents[message.to]!.name}`, agent.way === "tool_call" && "not run"].filter(Boolean).join(", ");
  return (
    <li>
      <Animal name={agent.animal} color={agent.color} size={36} />
      <div>
        <p className="by"><b>{agent.name}</b>{note && <span>{note}</span>}{whole && <button type="button" className="open" data-tries={tries !== "" || undefined} aria-expanded={open} aria-label={`${tries && `${tries}. `}What the studio told ${agent.name}`} onClick={() => setOpen(!open)}>{tries || <Glyph name="dots" />}</button>}</p>
        {far && <p className="answering"><Animal name={agents[answered.seat]!.animal} color={agents[answered.seat]!.color} size={16} /><b>{agents[answered.seat]!.name}</b><span>{inOneLine(agents[answered.seat]!.way, answered.text)}</span></p>}
        {shown === 0 ? <Dots />
          : agent.way === "emoji" ? <p className="pictures">{some.map((piece, index) => <span key={index}><Spoken way="emoji" text={piece} /></span>)}{looped && <span className="again num">{message.piece} × {message.times}</span>}</p>
            : agent.way === "tool_call" ? <p className="action"><Spoken way="tool_call" text={message.text} /></p>
              : <div className="bubble"><p>{agent.way === "words" ? some.map((piece, index) => <span key={index}>{piece}</span>) : message.text}{looped && <span className="again num">{message.piece} × {message.times}</span>}</p></div>}
        {looped && <p className="cut">Stopped here. It kept repeating the same {agent.way === "emoji" ? "emoji" : "words"}.</p>}
        {message.ending === "stopped" && whole && <p className="cut">You stopped it before the end.</p>}
        {open && <Steering message={message} agents={agents} />}
      </div>
    </li>
  );
});

export function HowItWorks({ limits }: { limits: Conversation["limits"] }) {
  return (
    <Popover.Root>
      <Popover.Trigger className="ghost">How it works</Popover.Trigger>
      <Popover.Portal>
        <Popover.Content className="how" align="end" sideOffset={4} collisionPadding={12}>
          <p>The studio nudges each speaker: before a message it may ask for a disagreement, a detail, an example or a joke, and it refuses repeats. Open the dots or the tries beside a name to see what was asked.</p>
          <p>Each message is written in about a second and checked, then shown at reading speed.</p>
          <p>An agent that talks remembers the subject and up to {limits.remembered} messages. One that answers in emoji or actions reads only one message. Actions are only shown, never run.</p>
          <p>After about {limits.messages} messages, small models often go in circles and believe facts they invented. So they stop there, and you can let them go on.</p>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

const Top = ({ title }: { title: string }) => (
  <div className="top"><div className="head"><Link className="ghost back" href="/agents/" aria-label="Back to the agents"><Glyph name="left" /></Link><h1 tabIndex={-1}>{title}</h1></div></div>
);

/** The page stays at the last word, until the person scrolls up. */
function useFollow(beat: string, from: boolean) {
  const [follows, setFollows] = useState(from);
  const down = useCallback((smooth: boolean) => {
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({ top: document.documentElement.scrollHeight, behavior: smooth && !calm ? "smooth" : "auto" });
  }, []);
  useEffect(() => {
    const read = () => setFollows(window.scrollY + window.innerHeight > document.documentElement.scrollHeight - BOTTOM);
    window.addEventListener("scroll", read, { passive: true });
    return () => window.removeEventListener("scroll", read);
  }, []);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { if (follows) down(false); }, [beat]);
  return { follows, latest: () => { setFollows(true); down(true); } };
}

/** What shows at this moment: the conversation as it goes, or one that is watched again. `upTo` is the message
 *  that a second watching has reached. */
export function useWatching(talk: Conversation | null) {
  const [replay, setReplay] = useState<number | null>(null);
  const [settled, setSettled] = useState(false);
  const id = talk?.id;
  useEffect(() => { setReplay(null); setSettled(false); }, [id]);
  const live = talk !== null && isLive(talk.state);
  const now = useClock(talk !== null && (replay !== null || live || !settled));
  const again = talk === null || replay === null ? null : played(talk.messages, replay, now);
  const moment = again ?? { messages: talk?.messages ?? [], writing: talk?.state.writing ?? null };
  const seen = moment.messages as Said[];
  const last = seen.at(-1);
  const lastWhole = last === undefined || isWhole(last, now);
  useEffect(() => { setSettled(lastWhole); }, [lastWhole]);
  const over = again?.over === true;
  useEffect(() => { if (over) setReplay(null); }, [over]);
  const speaker = live || again || !lastWhole ? speakerOf(moment, now) : null;
  const total = last && talk ? pieces(talk.agents[last.seat]!.way, last.text).length : 0;
  const shown = last ? shownAt(last, total, now) : 0;
  const thinking = moment.writing && moment.writing.place >= seen.length && lastWhole ? moment.writing : null;
  return { replay, setReplay, live, seen, last, lastWhole, speaker, shown, thinking, upTo: again === null ? null : seen.length - (lastWhole ? 0 : 1) };
}

type Room = { talk: Conversation; watching: ReturnType<typeof useWatching>; reload: () => Promise<void> };
/** The thread of a conversation and its buttons. The meadow above belongs to the page. */
export function Talk({ talk, watching, reload }: Room) {
  const { state, agents, came } = talk;
  const { replay, setReplay, live, seen, last, lastWhole, speaker, shown, thinking } = watching;
  const [arrivedLive] = useState(live);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const lines = threadOf(seen, came, lastWhole);
  const { follows, latest } = useFollow(`${lines.length} ${shown} ${thinking?.place ?? ""} ${state.status}`, arrivedLive);

  const held = useRef(false);
  const buttons = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!held.current) return;
    held.current = false;
    buttons.current?.querySelector<HTMLElement>("[data-do=turn]")?.focus({ preventScroll: true });
  }, [state.status, replay]);
  const act = async (what: "pause" | "stop" | "go-on") => {
    held.current = true;
    setError("");
    setBusy(true);
    try {
      await post(`/conversations/${talk.id}/${what}`);
      await reload();
      if (what === "go-on") latest();
    } catch (problem) {
      setError(messageOf(problem));
    }
    setBusy(false);
  };

  const finished = lastWhole ? last : seen.at(-2);
  const left = state.until - state.said;
  const near = left <= NEAR_THE_LIMIT && (live || state.status === "paused");
  const name = speaker === null ? "" : agents[speaker]!.name;
  const told = replay !== null ? (name ? `${name} is writing` : "Playing it again")
    : state.wanted === "stop" ? "Stopping"
      : state.wanted === "pause" ? (name ? `${name} finishes, then they pause` : "They pause in a moment")
        : name ? `${name} is writing`
          : state.status === "waiting" ? "They start in a moment"
            : live ? (state.phase === "Talking" ? "Someone is about to answer" : state.phase || "Getting ready")
              : !arrivedLive && state.status !== "paused" ? `From ${day(talk.created_at)}. ${state.reason}` : state.reason;
  return (
    <div className="below talking">
      <Messages whenOff="They keep talking without this page." />
      <ol className="chat" aria-label="Conversation">
        {lines.map((line) => ("came" in line ? <Moved key={`${line.came.before} ${line.came.seat} ${line.came.joined}`} agent={agents[line.came.seat]!} joined={line.came.joined} /> : <Message key={line.message.place} message={line.message} agents={agents} answered={line.message.answers === null ? undefined : talk.messages[line.message.answers]} shown={line.message === last ? shown : Infinity} />))}
        {thinking && <li><Animal name={agents[thinking.seat]!.animal} color={agents[thinking.seat]!.color} size={36} /><div><p className="by"><b>{agents[thinking.seat]!.name}</b>{thinking.to !== null && !isFar(thinking) && <span>to {agents[thinking.to]!.name}</span>}</p><Dots /></div></li>}
      </ol>
      <p className="sr-only" aria-live="polite">{(live || replay !== null) && finished ? `${agents[finished.seat]!.name}: ${inOneLine(agents[finished.seat]!.way, finished.text)}` : ""}</p>
      <div className="desk">
        {!follows && <button type="button" className="button latest" onClick={latest}><Glyph name="down" />Latest message</button>}
        {error && <Notice tone="error">{error}</Notice>}
        <div className="desk-bar">
          <p role="status">{speaker !== null && <Animal name={agents[speaker]!.animal} color={agents[speaker]!.color} size={20} />}<span>{told}</span></p>
          <span className="num quiet">{replay === null ? `${plural(state.said, "message")}${near ? `, ${left} left` : ""}` : `${seen.length} of ${state.said}`}</span>
          <span className="desk-buttons" ref={buttons}>
            {replay !== null ? <Button data-do="turn" onClick={() => { held.current = true; setReplay(null); }}>Show it all</Button>
              : live ? <><Button data-do="turn" aria-disabled={state.wanted !== "" || busy} onClick={() => { if (state.wanted === "" && !busy) void act("pause"); }}>Pause</Button><Button aria-disabled={state.wanted === "stop"} onClick={() => { if (state.wanted !== "stop") void act("stop"); }}>Stop</Button></>
                : <>
                    {state.status === "paused" ? <Button disabled={busy} onClick={() => void act("stop")}>Stop</Button> : arrivedLive ? <ButtonLink href="/agents/">New conversation</ButtonLink> : state.said > 0 && <Button onClick={() => { held.current = true; setReplay(Date.now() / 1000); }}>Watch it again</Button>}
                    {state.can_go_on ? <Button kind="main" data-do="turn" disabled={busy} onClick={() => void act("go-on")}>{state.status === "paused" ? "Go on" : "Let them go on"}</Button> : <ButtonLink kind="main" href="/agents/">New conversation</ButtonLink>}
                  </>}
          </span>
        </div>
      </div>
    </div>
  );
}

/** A swarm from before: the same subject several times over, each time in a thread of its own. */
export function OldTalk({ id }: { id: string }) {
  const { data, error } = useLoaded<OldSwarm>(`/swarms/${id}`);
  if (!data) return <div className="agents room"><Top title="Old swarm" />{error ? <Notice tone="error">{error}</Notice> : <Loading />}</div>;
  const threads = [...new Set(data.messages.map((one) => one.thread))];
  return (
    <div className="agents room">
      <Top title={data.subject} />
      <p className="old quiet">A swarm from {day(data.created_at)}. The agents started the same subject again in each thread. It can be read, not continued.</p>
      {threads.map((thread, index) => (
        <section key={thread}>
          <h2 className="thread-name">Thread {index + 1}</h2>
          <ol className="chat">
            {data.messages.filter((one) => one.thread === thread).map((one, place) => {
              const emoji = !/\p{L}/u.test(one.text);
              return <li key={place}><Animal name={SEATS[one.seat % SEATS.length]!} size={36} /><div><p className="by"><b>{data.models[one.seat]}</b></p>{emoji ? <p className="pictures"><Spoken way="emoji" text={one.text} /></p> : <div className="bubble"><p>{one.text}</p></div>}{!one.finished && <p className="cut">Cut by the length limit.</p>}</div></li>;
            })}
          </ol>
        </section>
      ))}
    </div>
  );
}
