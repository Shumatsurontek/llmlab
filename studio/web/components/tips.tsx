"use client";

import { useEffect, useRef, useState } from "react";

const EDGE = 12;
const GAP = 4;

/** One tooltip for the whole studio. A cell only shows it when its text is cut, or when it says something more. */
export function Tips() {
  const box = useRef<HTMLDivElement>(null);
  const [text, setText] = useState("");
  const [from, setFrom] = useState<DOMRect | null>(null);
  useEffect(() => {
    const show = (event: Event) => {
      const target = event.target instanceof Element ? event.target.closest<HTMLElement>("[data-tip]") : null;
      const inner = target?.querySelector<HTMLElement>(".message > span:last-child");
      const cut = target && [target, inner].some((element) => element && element.scrollWidth > element.clientWidth);
      const wanted = target && (target.dataset.tipAlways || cut) ? (target.dataset.tip ?? "") : "";
      setText(wanted);
      setFrom(wanted ? target!.getBoundingClientRect() : null);
    };
    const hide = () => setText("");
    const events = ["pointerover", "focusin"] as const;
    for (const name of events) document.addEventListener(name, show);
    for (const name of ["scroll", "keydown"] as const) document.addEventListener(name, hide, true);
    return () => {
      for (const name of events) document.removeEventListener(name, show);
      for (const name of ["scroll", "keydown"] as const) document.removeEventListener(name, hide, true);
    };
  }, []);
  useEffect(() => {
    const own = box.current;
    if (!own || !from) return;
    const { width, height } = own.getBoundingClientRect();
    own.style.left = `${Math.max(EDGE, Math.min(from.left, innerWidth - width - EDGE))}px`;
    own.style.top = `${from.bottom + height + EDGE > innerHeight ? from.top - height - GAP : from.bottom + GAP}px`;
  }, [text, from]);
  return text ? <div ref={box} className="tip" role="tooltip">{text}</div> : null;
}
