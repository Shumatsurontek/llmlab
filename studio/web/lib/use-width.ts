"use client";

import { type RefObject, useEffect, useState } from "react";

/** The width of a drawing, in whole pixels. Zero until it is on the page. */
export function useWidth(box: RefObject<HTMLElement | null>): number {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const own = box.current!;
    const measure = () => setWidth(Math.round(own.clientWidth));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(own);
    return () => observer.disconnect();
  }, [box]);
  return width;
}
