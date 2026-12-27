"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Button, ButtonLink, Emojis, Fold, Notice } from "@/components/kit";
import { Meadow } from "@/components/meadow";
import { Page } from "@/components/page";
import { Animal } from "@/components/squirrel";
import { messageOf, post } from "@/lib/api";
import { apart, callOf, isLive } from "@/lib/conversation";
import { day, plural, upper } from "@/lib/format";
import type { Agent, AgentsPage, AgentWay } from "@/lib/types";

const NOBODY_YET = 2;
const PORTRAITS_APART = 7;

/** What an agent says, the way it says it: words, emoji or an action. An action is only shown, never run. */
export function Spoken({ way, text }: { way: AgentWay; text: string }) {
  const call = way === "tool_call" ? callOf(text) : null;
  if (call) return <code className="call-line">{call.tool}({call.values.map(([name, value], index) => <span key={name}>{index > 0 && ", "}<i>{name}: </i>{value}</span>)})</code>;
  return <Emojis text={text} />;
}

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
    <li className="kin kin-edit" onKeyDown={(event) => { if (event.key === "Escape") done(false); }}>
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

function Kin({ agent, place, onEdit }: { agent: Agent; place: number; onEdit: () => void }) {
  return (
    <li className="kin">
      <span className="portrait"><Meadow seed={41 + place * PORTRAITS_APART} /><Animal name={agent.animal} color={agent.color} size={76} /></span>
      <div className="who"><h2>{agent.name}</h2>{agent.character && <p>{agent.character}</p>}<p className="quiet">{agent.made}</p></div>
      <div className="heard">{agent.heard && <><p className="quiet">{agent.heard.asked}</p><p className={agent.way === "emoji" ? "pictures" : undefined}><Spoken way={agent.way} text={agent.heard.answered} /></p></>}</div>
      <button type="button" className="ghost" data-edit={agent.id} aria-label={`Edit ${agent.name}`} onClick={onEdit}>Edit</button>
    </li>
  );
}

const Faces = ({ of }: { of: (Pick<Agent, "name" | "animal"> & { color?: string })[] }) => <span className="faces" role="img" aria-label={of.map((one) => one.name).join(", ")}>{of.map((one) => <Animal key={one.name} name={one.animal} color={one.color} size={24} />)}</span>;

function Earlier({ page }: { page: AgentsPage }) {
  const rows = [
    ...page.conversations.map((one) => ({ id: one.id, href: `/agents/talk/?id=${one.id}`, subject: one.subject, made: one.created_at, of: apart(one.agents, page), note: isLive(one) ? "Talking now" : plural(one.said, "message") })),
    ...page.swarms.map((one) => ({ id: one.id, href: `/agents/talk/?swarm=${one.id}`, subject: one.subject, made: one.created_at, of: one.models.map((name, seat) => ({ name, animal: page.animals[seat % page.animals.length]! })), note: "Old swarm" })),
  ];
  if (rows.length === 0) return null;
  return (
    <section className="earlier">
      <h2>Conversations</h2>
      <ul>{rows.map((row) => <li key={row.id}><Faces of={row.of} /><Link href={row.href}>{row.subject}</Link><span className="quiet num">{row.note}</span><span className="quiet num">{day(row.made)}</span></li>)}</ul>
    </section>
  );
}

export function AgentsList({ page, reload }: { page: AgentsPage; reload: () => Promise<void> }) {
  const [editing, setEditing] = useState<string | null>(null);
  const [back, setBack] = useState<string | null>(null);
  useEffect(() => {
    if (editing !== null || back === null) return;
    document.querySelector<HTMLElement>(`[data-edit="${CSS.escape(back)}"]`)?.focus();
    setBack(null);
  }, [editing, back]);
  const done = async (saved: boolean) => {
    if (saved) await reload();
    setBack(editing);
    setEditing(null);
  };
  const older = page.agents.filter((agent) => agent.older);
  const rows = (agents: Agent[]) => <ul className="kins">{agents.map((agent) => (agent.id === editing ? <Edit key={agent.id} agent={agent} page={page} done={(saved) => void done(saved)} /> : <Kin key={agent.id} agent={agent} place={page.agents.indexOf(agent)} onEdit={() => setEditing(agent.id)} />))}</ul>;
  return (
    <Page title="Agents" whenOff="A conversation in progress continues without it." actions={page.agents.length >= NOBODY_YET && <ButtonLink kind={editing ? undefined : "main"} href="/agents/new/">Start a conversation</ButtonLink>}><div className="agents">
      {page.agents.length === 0 && <Notice tone="quiet">No model is on this Mac yet. The first training brings one.</Notice>}
      {rows(page.agents.filter((agent) => !agent.older))}
      {older.length > 0 && <Fold title={plural(older.length, "older version")}>{rows(older)}</Fold>}
      <Earlier page={page} />
    </div></Page>
  );
}
