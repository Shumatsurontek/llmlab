"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { get, messageOf } from "./api";
import type { Pipeline, RunEvent } from "./types";

const SILENCE_MS = 14_000;
const OFFLINE_AFTER_MS = 1_500;
const RETRY_MS = 2_000;
const MAX_PAGES = 50;

export type Run = {
  pipeline: Pipeline | null;
  events: RunEvent[];
  /** False until the past events are all here: before that, nothing can be said about what is missing. */
  loaded: boolean;
  online: boolean;
  error: string;
  refresh: () => Promise<void>;
};

/** Loads a run, then follows it. Every event has a number, so a reload or a cut resumes at the right place. */
export function useRun(id: string): Run {
  const [pipeline, setPipeline] = useState<Pipeline | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [online, setOnline] = useState(true);
  const [error, setError] = useState("");
  const last = useRef(0);

  const refresh = useCallback(async () => {
    try {
      setPipeline(await get<Pipeline>(`/pipelines/${id}`));
      setError("");
    } catch (problem) {
      setError(messageOf(problem));
    }
  }, [id]);

  useEffect(() => {
    let closed = false;
    let source: EventSource | null = null;
    let heard = Date.now();
    let lostAt = 0;
    let waiting: RunEvent[] = [];
    let frame = 0;
    last.current = 0;
    setEvents([]);
    setLoaded(false);
    setPipeline(null);

    const flush = () => {
      frame = 0;
      const batch = waiting;
      waiting = [];
      if (batch.length > 0) setEvents((known) => [...known, ...batch]);
    };
    const add = (event: RunEvent) => {
      if (event.seq <= last.current) return;
      last.current = event.seq;
      waiting.push(event);
      if (frame === 0) frame = window.setTimeout(flush, 80);
    };
    const alive = () => {
      heard = Date.now();
      if (lostAt > 0) void refresh();
      lostAt = 0;
      setOnline(true);
    };
    const open = () => {
      source?.close();
      heard = Date.now();
      source = new EventSource(`/api/pipelines/${id}/stream?after=${last.current}`);
      source.onopen = alive;
      source.addEventListener("beat", alive);
      source.onmessage = (message) => {
        alive();
        const event = JSON.parse(message.data) as RunEvent;
        add(event);
        if (event.type === "step") void refresh();
      };
      source.onerror = () => {
        if (lostAt === 0) lostAt = Date.now();
      };
    };
    const load = async () => {
      await refresh();
      try {
        for (let page = 0; page < MAX_PAGES && !closed; page += 1) {
          const answer = await get<{ events: RunEvent[]; more: boolean }>(
            `/pipelines/${id}/events?after=${last.current}`,
          );
          answer.events.forEach(add);
          if (!answer.more) break;
        }
        if (!closed) {
          window.clearTimeout(frame);
          flush();
          setLoaded(true);
        }
      } catch {
        lostAt = Date.now();
      }
      if (!closed) open();
    };
    void load();
    const watch = window.setInterval(() => {
      if (lostAt === 0 && Date.now() - heard > SILENCE_MS) lostAt = Date.now();
      if (lostAt > 0 && Date.now() - lostAt > OFFLINE_AFTER_MS) {
        setOnline(false);
        if (source?.readyState !== EventSource.CONNECTING) open();
      }
    }, RETRY_MS);
    return () => {
      closed = true;
      window.clearInterval(watch);
      window.clearTimeout(frame);
      source?.close();
    };
  }, [id, refresh]);

  return { pipeline, events, loaded, online, error, refresh };
}
