"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { Glyph } from "@/components/glyph";
import { Fold, Notice } from "@/components/kit";
import { Stage } from "@/components/meadow";
import { Messages } from "@/components/page";
import { Animal } from "@/components/squirrel";
import { messageOf, post } from "@/lib/api";
import { aboutGroup, apart, isLive } from "@/lib/conversation";
import { plural } from "@/lib/format";
import type { Agent, AgentsPage } from "@/lib/types";

const MOST: Record<number, string> = { 2: "Two", 3: "Three", 4: "Four", 5: "Five" };

export function StartTalk({ page }: { page: AgentsPage }) {
  const router = useRouter();
  const [chosen, setChosen] = useState(page.suggested);
  const [subject, setSubject] = useState(page.subjects[0] ?? "");
  const [error, setError] = useState("");
  const [asking, setAsking] = useState(false);
  const room = apart(page.agents.filter((agent) => chosen.includes(agent.id)), page);
  const [tooMany, setTooMany] = useState(false);
  const full = room.length >= page.limits.agents;
  const note = aboutGroup(room, page.limits, page.free_gb);
  const live = page.conversations.find(isLive);
  const start = async () => {
    setError("");
    setAsking(true);
    try {
      const { id } = await post<{ id: string }>("/conversations", { subject, agents: room.map((agent) => agent.id) });
      router.push(`/agents/talk/?id=${id}`);
    } catch (problem) {
      setError(messageOf(problem));
      setAsking(false);
    }
  };
  const folded = page.agents.filter((agent) => agent.older && !page.suggested.includes(agent.id));
  const guest = (agent: Agent) => {
    const here = chosen.includes(agent.id);
    return <label key={agent.id}><input type="checkbox" checked={here} aria-disabled={!here && full} onChange={() => { setTooMany(!here && full); if (here || !full) setChosen(here ? chosen.filter((id) => id !== agent.id) : [...chosen, agent.id]); }} /><Animal name={agent.animal} color={(room.find((one) => one.id === agent.id) ?? agent).color} size={28} /><span>{agent.name}</span></label>;
  };
  return (
    <form className="agents gather" onSubmit={(event) => { event.preventDefault(); void start(); }}>
      <div className="head"><Link className="ghost back" href="/agents/" aria-label="Back to the agents"><Glyph name="left" /></Link><h1 tabIndex={-1}>Start a conversation</h1></div>
      <Stage agents={room} />
      <div className="gather-in">
        <Messages />
        {live && <Notice tone="quiet" action={<Link className="button" href={`/agents/talk/?id=${live.id}`}>Watch it</Link>}>A conversation is already going on. This Mac runs one at a time.</Notice>}
        {error && <Notice tone="error">{error}</Notice>}
        <fieldset className="guests">
          <legend>Who’s talking?</legend>
          {page.agents.filter((agent) => !folded.includes(agent)).map(guest)}
          {folded.length > 0 && <Fold title={plural(folded.length, "older version")}><div className="guests">{folded.map(guest)}</div></Fold>}
        </fieldset>
        <p className="room-note" role="status">{tooMany ? `${MOST[page.limits.agents]} is the most. Take one out first.` : note.text}</p>
        <label className="about">What do they talk about?<textarea className="field" rows={2} maxLength={page.limits.subject_chars} value={subject} onChange={(event) => setSubject(event.target.value)} /></label>
        <p className="ideas">{page.subjects.filter((one) => one !== subject).map((one) => <button key={one} type="button" className="ghost" onClick={() => setSubject(one)}>{one}</button>)}</p>
        <div className="go"><p className="quiet">On this Mac, free. They stop after {page.limits.messages} messages, and you can let them go on.</p><button className="button" data-kind="main" disabled={note.stops || !subject.trim() || asking || live !== undefined}>{asking ? "Starting" : "Start"}</button></div>
      </div>
    </form>
  );
}
