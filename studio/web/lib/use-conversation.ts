"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { get, messageOf } from "./api";
import { isLive, merged } from "./conversation";
import type { Conversation } from "./types";

type News = Pick<Conversation, "state" | "messages">;

/** A conversation as it goes. It is read whole once, then followed while it is live. Leaving stops nothing. */
export function useConversation(id: string) {
  const [data, setData] = useState<Conversation | null>(null);
  const [error, setError] = useState("");
  const last = useRef(-1);
  const reload = useCallback(async () => {
    try {
      const found = await get<Conversation>(`/conversations/${id}`);
      last.current = found.messages.at(-1)?.place ?? -1;
      setData(found);
      setError("");
    } catch (problem) {
      setError(messageOf(problem));
    }
  }, [id]);
  useEffect(() => { void reload(); }, [reload]);
  const live = data !== null && isLive(data.state);
  useEffect(() => {
    if (!live) return;
    const source = new EventSource(`/api/conversations/${id}/stream?after=${last.current}`);
    source.onmessage = (event) => {
      const news = JSON.parse(event.data) as News;
      last.current = Math.max(last.current, news.messages.at(-1)?.place ?? -1);
      setData((known) => known && { ...known, state: news.state, messages: merged(known.messages, news.messages, news.state.said) });
    };
    return () => source.close();
  }, [id, live]);
  return { data, error, reload };
}

const TICK_MS = 50;
/** The time in seconds, moving only while something is being shown. */
export function useClock(moving: boolean): number {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    setNow(Date.now() / 1000);
    if (!moving) return;
    const timer = window.setInterval(() => setNow(Date.now() / 1000), TICK_MS);
    return () => window.clearInterval(timer);
  }, [moving]);
  return now;
}
