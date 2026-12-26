"use client";

import { useEffect, useState } from "react";

const PHONE = "(max-width: 800px)";

/** Whether the page has the width of a phone, where a table shows its first columns only. */
export function useNarrow(): boolean {
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const query = window.matchMedia(PHONE);
    const read = () => setNarrow(query.matches);
    read();
    query.addEventListener("change", read);
    return () => query.removeEventListener("change", read);
  }, []);
  return narrow;
}
