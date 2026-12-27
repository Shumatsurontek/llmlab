"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Glyph } from "@/components/glyph";
import { Button, Loading, Notice } from "@/components/kit";
import { Stage } from "@/components/meadow";
import { Messages } from "@/components/page";
import { CallSaphira } from "@/components/saphira";
import { Spoken } from "@/components/spoken";
import { Animal } from "@/components/squirrel";
import { HowItWorks, Talk, useWatching } from "@/components/talk-live";
import { messageOf, post } from "@/lib/api";
import { aboutGroup, isLive } from "@/lib/conversation";
import { day, plural, upper } from "@/lib/format";
import { colorFor, colorAway, drawn, isWaiting, presentAt, type Spot, spotsOf } from "@/lib/gather";
import type { Agent, AgentsPage, TalkAgent } from "@/lib/types";
import { useCarry, useLanding } from "@/lib/use-carry";
import { useConversation } from "@/lib/use-conversation";
import { useLoaded } from "@/lib/use-loaded";
import { useNarrow } from "@/lib/use-narrow";

const NOTE_MS = 4000;
const NOBODY: (Spot | null)[] = [null, null, null, null];
const LEAST = "Two is the least. Bring someone in first.";

function Edit({ agent, page, done }: { agent: Agent; page: AgentsPage; done: (saved: boolean) => void }) {
  const [name, setName] = useState(agent.name);
  const [animal, setAnimal] = useState(agent.animal);
  const [character, setCharacter] = useState(agent.character);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const first = useRef<HTMLInputElement>(null);
  useEffect(() => first.current?.focus(), []);
  const send = async (path: string, body: object) => {
    setBusy(true);
    setError("");
    try {
      await post(path, body);
      done(true);
    } catch (problem) {
      setError(messageOf(problem));
      setBusy(false);
    }
  };
  return (
    <li className="kin-edit" onKeyDown={(event) => { if (event.key === "Escape") done(false); }}>
      <form aria-label={`Edit ${agent.name}`} onSubmit={(event) => { event.preventDefault(); void send("/agents/change", { id: agent.id, name, animal, character }); }}>
        <fieldset className="animals">
          <legend>Animal</legend>
          {page.animals.map((one) => <label key={one}><input type="radio" name="animal" value={one} checked={animal === one} onChange={() => setAnimal(one)} /><Animal name={one} color={agent.color} size={48} /><span>{upper(one)}</span></label>)}
        </fieldset>
        <label>Name<input ref={first} className="field" value={name} maxLength={page.limits.name_chars} required autoComplete="off" onChange={(event) => setName(event.target.value)} /><span className="quiet">One word. The others call it by this name.</span></label>
        <label>Character<textarea className="field" rows={2} value={character} maxLength={page.limits.character_chars} onChange={(event) => setCharacter(event.target.value)} /><span className="quiet">{agent.talks ? "It is told this before each message, and the others know it too." : "Only the others read this. It keeps to what it learned."}</span></label>
        {error && <p className="refusal wide" role="alert">{error}</p>}
        <div className="form-end">
          {agent.changed && <button type="button" className="ghost" disabled={busy} onClick={() => void send("/agents/forget", { id: agent.id })}>Back to how it came</button>}
          <Button onClick={() => done(false)}>Cancel</Button><button className="button" data-kind="main" disabled={busy}>Save</button>
        </div>
      </form>
    </li>
  );
}

function Example({ agent: { way, heard } }: { agent: Agent }) {
  if (!heard) return null;
  if (way === "words") return <div className="example"><p className="words">{heard.answered}</p></div>;
  return <div className="example"><p className="asked">{heard.asked}</p><p className={way === "emoji" ? "pictures" : undefined}><Spoken way={way} text={heard.answered} /></p></div>;
}

type Card = { agent: Agent; here: boolean; onChoose: (id: string) => void; onEdit: (id: string) => void };
const One = memo(function One({ agent, here, onChoose, onEdit }: Card) {
  return (
    <li className="one" data-agent={agent.id} data-here={here}>
      <Animal name={agent.animal} color={agent.color} size={agent.older ? 44 : 56} />
      <div>
        <div className="one-name">
          <button type="button" className="choose" data-key={`pick ${agent.id}`} aria-pressed={here} onClick={() => onChoose(agent.id)}>{agent.name}{here && <Glyph name="check" />}</button>
          <span className="quiet">{agent.made}</span>
          <button type="button" className="ghost" data-edit data-key={`edit ${agent.id}`} aria-label={`Edit ${agent.name}`} onClick={() => onEdit(agent.id)}>Edit</button>
        </div>
        {agent.character && <p>{agent.character}</p>}
        <Example agent={agent} />
      </div>
    </li>
  );
});

type Away = { agents: Agent[]; open: boolean; colorOf: (id: string) => string; onBring: (id: string) => void };
/** Those who aren't in the conversation, always in reach. On a phone they show once a free place is touched. */
const Others = ({ agents, open, colorOf, onBring }: Away) => (
  <div className="others" data-open={open}>
    <ul aria-label="Not in the conversation">
      {agents.map((agent) => <li key={agent.id}><button type="button" data-agent={agent.id} data-key={`away ${agent.id}`} title={agent.made} aria-label={`Bring ${agent.name} in`} onClick={() => onBring(agent.id)}><Animal name={agent.animal} color={colorOf(agent.id)} size={24} />{agent.name}</button></li>)}
    </ul>
  </div>
);

const Faces = ({ of }: { of: (Pick<Agent, "name" | "animal"> & { color?: string })[] }) => <span className="faces" role="img" aria-label={of.map((one) => one.name).join(", ")}>{of.map((one) => <Animal key={one.name} name={one.animal} color={one.color} size={24} />)}</span>;

const Earlier = memo(function Earlier({ page }: { page: AgentsPage }) {
  const rows = [
    ...page.conversations.map((one) => ({ id: one.id, href: `/agents/?id=${one.id}`, subject: one.subject, made: one.created_at, of: one.agents, note: isLive(one) ? "Talking now" : plural(one.said, "message") })),
    ...page.swarms.map((one) => ({ id: one.id, href: `/agents/?swarm=${one.id}`, subject: one.subject, made: one.created_at, of: one.models.map((name, seat) => ({ name, animal: page.animals[seat % page.animals.length]! })), note: "Old swarm" })),
  ];
  if (rows.length === 0) return null;
  return (
    <section className="earlier">
      <h2>Conversations</h2>
      <ul>{rows.map((row) => <li key={row.id}><Faces of={row.of} /><Link href={row.href}>{row.subject}</Link><span className="quiet num">{row.note}</span><span className="quiet num">{day(row.made)}</span></li>)}</ul>
    </section>
  );
});

/** A sentence over the sky. It goes by itself, unless it waits for an answer. */
function useNote() {
  const [note, setNote] = useState("");
  const timer = useRef(0);
  const tell = useCallback((text: string) => {
    window.clearTimeout(timer.current);
    setNote(text);
    if (text) timer.current = window.setTimeout(() => setNote(""), NOTE_MS);
  }, []);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  return { note, tell };
}

/** Focus goes where the last action left something to do, once it is there. */
function useFocus() {
  const wanted = useRef<string[]>([]);
  useLayoutEffect(() => {
    const found = wanted.current.map((key) => document.querySelector<HTMLElement>(key)).find(Boolean);
    if (!found) return;
    wanted.current = [];
    found.focus({ preventScroll: true });
  });
  return useCallback((...keys: string[]) => { wanted.current = keys; }, []);
}
const keyOf = (kind: "pick" | "sitter" | "away" | "edit", id: string) => `[data-key="${CSS.escape(`${kind} ${id}`)}"]`;

type Chosen = { id: string; place: number; color: string };

/** The agents and their conversation, on one page: the meadow stays where it is when they start to talk. */
export function Agents({ page, reload, id }: { page: AgentsPage; reload: () => Promise<void>; id: string | null }) {
  const router = useRouter();
  const narrow = useNarrow();
  const { data: talk, error: lost, reload: again } = useConversation(id);
  const [chosen, setChosen] = useState<Chosen[]>([]);
  const [asking, setAsking] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [subject, setSubject] = useState(page.subjects[0] ?? "");
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const [open, setOpen] = useState(false);
  const [answers, setAnswers] = useState(0);
  const { note, tell } = useNote();
  const focus = useFocus();
  const talking = id !== null;
  const watching = useWatching(talk);

  const known = useMemo(() => new Map(page.agents.map((agent) => [agent.id, agent])), [page]);
  const gathered = useMemo(() => chosen.flatMap((one) => { const agent = known.get(one.id); return agent ? [{ ...agent, place: one.place, color: one.color }] : []; }), [chosen, known]);
  const spots = useMemo(() => {
    if (!talking) return spotsOf(gathered, []);
    if (!talk) return gathered.length > 0 ? spotsOf(gathered, []) : NOBODY;
    if (watching.upTo !== null) return spotsOf(presentAt(talk.agents, talk.came, watching.upTo), []);
    return spotsOf(talk.agents.filter((agent) => agent.here), talk.asked);
  }, [talking, talk, gathered, watching.upTo]);
  const still = talking && (!talk || watching.upTo !== null || !(isLive(talk.state) || talk.state.can_go_on));
  const inside: TalkAgent[] = spots.flatMap((spot) => (spot ? [spot.agent, ...(spot.next ? [spot.next.agent] : [])] : []));
  const spotOf = (agentId: string) => spots.findIndex((spot) => spot !== null && (spot.agent.id === agentId || spot.next?.agent.id === agentId));
  const nameOf = (agentId: string) => inside.find((one) => one.id === agentId)?.name ?? known.get(agentId)?.name ?? "";
  const colorOf = (agentId: string) => {
    const worn = inside.find((one) => one.id === agentId);
    if (worn) return worn.color;
    const agent = talk?.agents.find((one) => one.id === agentId) ?? known.get(agentId)!;
    return colorFor(agent, inside, talk?.agents.filter((one) => !one.here && one.id !== agentId) ?? [], page);
  };
  const isFree = (spot: Spot | null) => spot === null || (spot.soon === "leaves" && spot.next === null);
  const staying = spots.reduce((sum, spot) => sum + (spot && spot.soon !== "leaves" ? 1 : 0) + (spot?.next ? 1 : 0), 0);

  const carry = useCarry({
    taken: spots.map((spot) => !isFree(spot)), isIn: (agentId) => spotOf(agentId) >= 0, colorOf,
    onLift: () => { setAsking(null); tell(""); },
    onDrop: (agentId, at) => { if (at === null) out(agentId); else put(agentId, at); },
  });
  useLanding(carry.land, drawn(spots, answers));

  const change = async (steps: [string, object][], told: string) => {
    try {
      for (const [path, body] of steps) await post(`/conversations/${id}/${path}`, body);
      tell(told);
    } catch (problem) {
      tell(messageOf(problem));
    }
    await again();
    setAnswers((count) => count + 1);
  };

  const putInTalk = (agentId: string, at: number, now: number) => {
    const [there, name] = [spots[at], nameOf(agentId)];
    if (at === now) return carry.land();
    const waits = isWaiting(spots[now], agentId);
    if (now >= 0 && !waits) return void change([["move", { agent: agentId, place: at }]], "");
    const first: [string, object][] = waits ? [["undo", { number: spots[now]!.next!.number }]] : [];
    const joins = { joins: agentId, leaves: null, place: at };
    if (!there) return void change([...first, ["change", joins]], `${name} joins at the next turn.`);
    if (there.soon === "joins") return void change([...first, ["undo", { number: there.number }], ["change", joins]], `${name} joins at the next turn.`);
    const swap = { ...joins, leaves: there.agent.id, place: null };
    const told = `${name} takes ${there.agent.name}’s place at the next turn.`;
    if (there.next && there.next.number === there.number) return void change([...first, ["undo", { number: there.number }], ["change", swap]], told);
    if (there.next) return void change([...first, ["undo", { number: there.next.number }], ["change", joins]], told);
    return void change([...first, ["change", there.soon === "leaves" ? joins : swap]], told);
  };

  function put(agentId: string, wanted: number | null = null) {
    const now = spotOf(agentId);
    const at = wanted ?? spots.findIndex(isFree);
    if (at < 0) {
      setAsking(agentId);
      focus(".sitter");
      return;
    }
    carry.from(agentId);
    setAsking(null);
    setOpen(false);
    if (talking) return putInTalk(agentId, at, now);
    const [there, before] = [spots[at], spots[now]];
    if (now >= 0) {
      if (now === at) return carry.land();
      return setChosen(chosen.map((one) => (one.id === agentId ? { ...one, place: at } : one.id === there?.agent.id ? { ...one, place: before!.agent.place! } : one)));
    }
    const others = gathered.filter((one) => one.id !== there?.agent.id);
    if (there) { carry.from(there.agent.id); tell(`${nameOf(agentId)} is in, ${there.agent.name} is out.`); } else tell("");
    setChosen([...chosen.filter((one) => one.id !== there?.agent.id), { id: agentId, place: at, color: colorFor(known.get(agentId)!, others, [], page) }]);
  }

  function out(agentId: string) {
    const spot = spots[spotOf(agentId)]!;
    carry.from(agentId);
    if (!talking) {
      tell("");
      return setChosen(chosen.filter((one) => one.id !== agentId));
    }
    const takenBack = spot.next?.agent.id === agentId ? spot.next.number : spot.soon === "joins" ? spot.number : null;
    if (takenBack !== null) return void change([["undo", { number: takenBack }]], "").then(() => focus(keyOf("away", agentId)));
    if (spot.soon === "leaves") return void change([...(spot.next && spot.next.number !== spot.number ? [["undo", { number: spot.next.number }] as [string, object]] : []), ["undo", { number: spot.number }]], `${spot.agent.name} stays.`);
    void change([["change", { joins: null, leaves: agentId, place: null }]], `${spot.agent.name} leaves at the next turn.`);
  }

  const onAgent = (agentId: string) => {
    if (asking) {
      const guest = asking;
      put(guest, spotOf(agentId));
      return focus(keyOf("pick", guest), keyOf("sitter", agentId));
    }
    out(agentId);
    if (!talking) focus(`.sitter:not(${keyOf("sitter", agentId)})`, keyOf("pick", agentId));
  };
  const nobody = () => { if (asking) focus(keyOf("pick", asking), keyOf("away", asking)); setAsking(null); };
  const onChoose = useStable((agentId: string) => (spotOf(agentId) >= 0 ? out(agentId) : put(agentId)));
  const onEdit = useStable((agentId: string) => setEditing(agentId));
  const chooseForMe = () => {
    page.suggested.forEach(carry.from);
    const group: (Agent & { place: number })[] = [];
    for (const [place, agentId] of page.suggested.entries()) { const agent = known.get(agentId)!; group.push({ ...agent, place, color: colorFor(agent, group, [], page) }); }
    setChosen(group.map(({ id: agentId, place, color }) => ({ id: agentId, place, color })));
    focus("[data-key=start]");
  };
  const edited = async (saved: boolean) => {
    if (saved) await reload();
    if (editing) focus(keyOf("edit", editing));
    setEditing(null);
  };

  const live = page.conversations.find(isLive);
  const about = aboutGroup(gathered, page.limits, page.free_gb);
  const start = async () => {
    setError("");
    setStarting(true);
    try {
      const made = await post<{ id: string }>("/conversations", { subject, seats: chosen.map(({ id: agent, place, color }) => ({ agent, place, color })) });
      router.push(`/agents/?id=${made.id}`, { scroll: false });
    } catch (problem) {
      setError(messageOf(problem));
    }
    setStarting(false);
  };

  const wasTalking = useRef(talking);
  useEffect(() => {
    window.scrollTo(0, 0);
    setAsking(null);
    setEditing(null);
    setOpen(false);
    tell("");
    if (wasTalking.current && !talking) void reload();
    wasTalking.current = talking;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);
  const refusals = useRef<{ id: string; count: number } | null>(null);
  useEffect(() => {
    if (!talk) return;
    const last = talk.refused.at(-1);
    if (last && refusals.current?.id === talk.id && talk.refused.length > refusals.current.count) tell(last.reason);
    refusals.current = { id: talk.id, count: talk.refused.length };
  }, [talk, tell]);

  const over = carry.over && { agent: { id: carry.over.id, name: nameOf(carry.over.id), animal: (inside.find((one) => one.id === carry.over!.id) ?? known.get(carry.over.id)!).animal, color: colorOf(carry.over.id) }, at: carry.over.at };
  const hovering = () => {
    if (!over) return "";
    const from = spotOf(over.agent.id);
    const [isIn, waits] = [from >= 0, isWaiting(spots[from], over.agent.id)];
    const there = over.at === null ? null : spots[over.at]!;
    if ((!isIn || (waits && over.at !== from)) && over.at !== null && !isFree(there)) return `Four is the most. Let go to swap ${there!.agent.name} for ${over.agent.name}.`;
    if (waits && over.at === null) return `Let go to keep ${over.agent.name} out.`;
    if (isIn && over.at === null) return talking && staying <= page.limits.fewest && spots[spotOf(over.agent.id)]!.soon === "" ? LEAST : `Let go to take ${over.agent.name} out.`;
    return !isIn && !spots.some(isFree) ? `Four is the most. Drop ${over.agent.name} on someone to swap.` : "";
  };
  const said = over ? hovering() : asking ? `${narrow ? "" : "Four is the most. "}Who makes room for ${nameOf(asking)}?` : note;
  const speaker = watching.speaker === null || !talk ? null : spotOf(talk.agents[watching.speaker]!.id);
  const away = page.agents.filter((agent) => spotOf(agent.id) < 0);
  const cards = (older: boolean) => page.agents.filter((agent) => agent.older === older).map((agent) => (agent.id === editing ? <Edit key={agent.id} agent={agent} page={page} done={(saved) => void edited(saved)} /> : <One key={agent.id} agent={agent} here={spotOf(agent.id) >= 0} onChoose={onChoose} onEdit={onEdit} />));

  return (
    <div className={talking ? "agents room" : "agents"} data-mode={talking ? "talk" : "gather"} onKeyDown={(event) => { if (event.key === "Escape" && asking) nobody(); }} {...carry.on}>
      <div className="top">
        <div className="head">
          {talking && <Link className="ghost back" href="/agents/" aria-label="Back to the agents"><Glyph name="left" /></Link>}
          <h1 tabIndex={-1}>{talking ? (talk?.subject ?? "Conversation") : "Agents"}</h1>
          <HowItWorks limits={page.limits} />{!talking && <CallSaphira />}
        </div>
        <Stage spots={spots} speaker={speaker !== null && speaker >= 0 ? speaker : null} carried={over} talking={talking} still={still} asking={asking ? nameOf(asking) : ""} onAgent={onAgent} onBring={() => setOpen(!open)} say={said && <>{said}{asking && !over && <button type="button" className="ghost" onClick={nobody}>Nobody</button>}</>}>
          {!talking && inside.length === 0 && !over && page.agents.length > 0 && <li className="invite"><span>{narrow ? "Tap two to four agents." : "Drag two to four agents here, or click them."}</span>{page.suggested.length >= page.limits.fewest && <button type="button" className="ghost" onClick={chooseForMe}>Choose for me</button>}</li>}
        </Stage>
        {talking && !still && away.length > 0 && <Others agents={away} open={open || spots.every(Boolean)} colorOf={(agentId) => colorAway(known.get(agentId)!, talk?.agents ?? [])} onBring={(agentId) => { put(agentId); focus(keyOf("sitter", agentId)); }} />}
      </div>
      {talking ? (talk ? <Talk key={talk.id} talk={talk} watching={watching} reload={again} /> : <div className="below">{lost ? <Notice tone="error">{lost}</Notice> : <Loading />}</div>) : (
        <div className="below">
          <Messages whenOff="A conversation in progress continues without it." />
          {live && <Notice tone="quiet" action={<Link className="button" href={`/agents/?id=${live.id}`}>Watch it</Link>}>A conversation is already going on. This Mac runs one at a time.</Notice>}
          {error && <Notice tone="error">{error}</Notice>}
          {page.agents.length === 0 ? <Notice tone="quiet">No model is on this Mac yet. The first training brings one.</Notice> : (
            <form className="compose" onSubmit={(event) => { event.preventDefault(); void start(); }}>
              <input className="field" data-key="subject" aria-label="What do they talk about?" placeholder="What do they talk about?" maxLength={page.limits.subject_chars} autoComplete="off" value={subject} onChange={(event) => setSubject(event.target.value)} />
              <button className="button" data-kind="main" data-key="start" disabled={about.stops || !subject.trim() || starting || live !== undefined}>{starting ? "Starting" : "Start"}</button>
              <p role="status">{about.text}</p>
              <button type="button" className="ghost" onClick={() => setSubject(page.subjects[(page.subjects.indexOf(subject) + 1) % page.subjects.length]!)}>Another subject</button>
            </form>
          )}
          <ul className="flock" aria-label="Agents">{cards(false)}</ul>
          {page.agents.some((agent) => agent.older) && <><h2 className="older">Older versions</h2><ul className="flock" data-older aria-label="Older versions">{cards(true)}</ul></>}
          <Earlier page={page} />
        </div>
      )}
    </div>
  );
}

/** The same function all along, so that the cards aren't drawn again at every move, with today's values inside. */
function useStable<Given extends unknown[]>(act: (...given: Given) => void): (...given: Given) => void {
  const latest = useRef(act);
  latest.current = act;
  return useCallback((...given: Given) => latest.current(...given), []);
}

export function AgentsPlace({ id }: { id: string | null }) {
  const { data, error, reload } = useLoaded<AgentsPage>("/agents");
  if (!data) return <div className="agents"><div className="top"><div className="head"><h1 tabIndex={-1}>Agents</h1></div></div>{error ? <Notice tone="error">{error}</Notice> : <Loading />}</div>;
  return <Agents page={data} reload={reload} id={id} />;
}
