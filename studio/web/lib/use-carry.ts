"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { landingAt } from "./gather";

const FAR_ENOUGH = 6;
const FLY_MS = 190;
const [ABOVE, BELOW] = [20, 10];
const HELD_AT = 0.6;

type Held = { id: string; x: number; y: number; ghost: HTMLElement | null; at: number | null };
type Options = { taken: boolean[]; isIn: (id: string) => boolean; colorOf: (id: string) => string; onLift: () => void; onDrop: (id: string, at: number | null) => void };

const pictureOf = (root: HTMLElement, id: string) => {
  const name = CSS.escape(id);
  return root.querySelector<SVGElement>(`.sitter[data-agent="${name}"] > svg`) ?? root.querySelector<SVGElement>(`[data-agent="${name}"] > svg`);
};
const middle = (box: DOMRect) => [box.left + box.width / 2, box.top + box.height / 2] as const;

/** Carries an agent with the mouse or a pen: its animal follows the pointer, and flies to where it ends up. A finger
 *  scrolls the page, and a click stays a click until the pointer has really moved. */
export function useCarry(options: Options) {
  const root = useRef<HTMLDivElement>(null);
  const latest = useRef(options);
  latest.current = options;
  const held = useRef<Held | null>(null);
  const dropped = useRef(false);
  const flights = useRef<{ id: string; from: DOMRect; ghost: HTMLElement | null }[]>([]);
  const [over, setOver] = useState<{ id: string; at: number | null } | null>(null);

  const copyOf = useCallback((id: string, color?: string) => {
    const picture = pictureOf(root.current!, id);
    if (!picture) return null;
    const ghost = document.createElement("div");
    ghost.className = "carried";
    ghost.append(picture.cloneNode(true));
    if (color) ghost.firstElementChild!.setAttribute("data-color", color);
    root.current!.append(ghost);
    return ghost;
  }, []);

  /** Each one that moved flies from where it was to where it is now, also when it has to go back. */
  const land = useCallback(() => {
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    for (const { id, from, ghost } of flights.current.splice(0)) {
      const target = pictureOf(root.current!, id);
      if (calm || !target) { ghost?.remove(); continue; }
      const flyer = ghost ?? copyOf(id)!;
      const size = flyer.offsetWidth;
      const pose = (box: DOMRect) => { const [x, y] = middle(box); return { transform: `translate(${x - size / 2}px, ${y - size / 2}px) scale(${box.width / size})` }; };
      target.style.visibility = "hidden";
      const show = () => { flyer.remove(); target.style.visibility = ""; };
      flyer.animate([pose(from), pose(target.getBoundingClientRect())], { duration: FLY_MS, easing: "cubic-bezier(.2,.7,.2,1)", fill: "both" }).finished.then(show, show);
    }
  }, [copyOf]);
  const from = useCallback((id: string) => {
    const picture = flights.current.some((one) => one.id === id) ? null : pictureOf(root.current!, id);
    if (picture) flights.current.push({ id, from: picture.getBoundingClientRect(), ghost: null });
  }, []);

  const release = useCallback((cancelled: boolean) => {
    const was = held.current;
    held.current = null;
    if (!was?.ghost) return;
    dropped.current = true;
    window.setTimeout(() => { dropped.current = false; });
    document.documentElement.classList.remove("dragging");
    flights.current.push({ id: was.id, from: was.ghost.getBoundingClientRect(), ghost: was.ghost });
    setOver(null);
    if (cancelled || (was.at === null && !latest.current.isIn(was.id))) land();
    else latest.current.onDrop(was.id, was.at);
  }, [land]);

  useEffect(() => {
    const landing = (x: number, y: number, id: string) => {
      const box = root.current!.querySelector(".stage")!.getBoundingClientRect();
      if (x < box.left || x > box.right || y < box.top - ABOVE || y > box.bottom + BELOW) return null;
      const middles = [...root.current!.querySelectorAll(".places > [data-at]")].map((place) => middle(place.getBoundingClientRect())[0]);
      return landingAt(x, middles, latest.current.taken, latest.current.isIn(id));
    };
    const move = (event: PointerEvent) => {
      const now = held.current;
      if (!now) return;
      const lifting = now.ghost === null;
      if (lifting) {
        if (Math.hypot(event.clientX - now.x, event.clientY - now.y) < FAR_ENOUGH) return;
        now.ghost = copyOf(now.id, latest.current.colorOf(now.id));
        if (!now.ghost) { held.current = null; return; }
        document.documentElement.classList.add("dragging");
        latest.current.onLift();
      }
      const size = now.ghost!.offsetWidth;
      now.ghost!.style.transform = `translate(${event.clientX - size / 2}px, ${event.clientY - size * HELD_AT}px)`;
      const at = landing(event.clientX, event.clientY, now.id);
      now.ghost!.dataset.over = String(at !== null);
      if (lifting || at !== now.at) { now.at = at; setOver({ id: now.id, at }); }
    };
    const up = () => release(false);
    const cancel = () => release(true);
    const key = (event: KeyboardEvent) => { if (event.key === "Escape" && held.current?.ghost) { event.stopPropagation(); release(true); } };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", cancel);
    window.addEventListener("blur", cancel);
    window.addEventListener("keydown", key, true);
    return () => {
      held.current?.ghost?.remove();
      document.documentElement.classList.remove("dragging");
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", cancel);
      window.removeEventListener("blur", cancel);
      window.removeEventListener("keydown", key, true);
    };
  }, [copyOf, release]);

  const on = {
    ref: root,
    onPointerDown: (event: React.PointerEvent) => {
      const target = event.target as Element;
      const id = target.closest<HTMLElement>("[data-agent]")?.dataset.agent;
      if (id && event.button === 0 && event.pointerType !== "touch" && !target.closest("[data-edit]")) held.current = { id, x: event.clientX, y: event.clientY, ghost: null, at: null };
    },
    onClickCapture: (event: React.MouseEvent) => { if (dropped.current) { event.preventDefault(); event.stopPropagation(); } },
    onDragStart: (event: React.DragEvent) => event.preventDefault(),
  };
  return { on, over, from, land, root };
}

/** Runs `land` once the page shows a new group. */
export function useLanding(land: () => void, group: string) {
  useLayoutEffect(land, [land, group]);
}
