import { Squirrel } from "@/components/squirrel";

const PATHS = {
  home: <path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z" />,
  data: <path d="M4 6h16M4 12h16M4 18h10" />,
  training: <path d="m3 19 6-11 4 6 3-4 5 9z" />,
  answers: <path d="M21 12a8 8 0 0 1-11.6 7.1L4 20.5l1.4-4.6A8 8 0 1 1 21 12z" />,
  benchmark: <path d="M5 20v-6M12 20V5M19 20v-9" />,
  models: <path d="m12 3 8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9" />,
  agents: <><path d="M15 13a6 6 0 0 1-8.600 5.300L3 19.300l1-3.200A6 6 0 1 1 15 13z" /><path d="M12 5.500A6 6 0 0 1 20 14l1 3-3-.8" /></>,
  settings: <><path d="M4 7h10M18 7h2M4 17h2M10 17h10" /><circle cx="16" cy="7" r="2" /><circle cx="8" cy="17" r="2" /></>,
  new: <path d="M12 5v14M5 12h14" />,
  up: <path d="M12 19V5M6 11l6-6 6 6" />,
  check: <path d="m5 12 5 5 9-10" />,
  down: <path d="m8 9 4-4 4 4M8 15l4 4 4-4" />,
  eye: <><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z" /><circle cx="12" cy="12" r="3" /></>,
  dots: <path d="M5 12h.01M12 12h.01M19 12h.01" />,
  cross: <path d="M6 6l12 12M18 6 6 18" />,
  file: <path d="M6 3h8l4 4v14H6zM14 3v4h4" />,
  right: <path d="m9 6 6 6-6 6" />,
  left: <path d="m14 6-6 6 6 6" />,
  out: <path d="M7 17 17 7M8 7h9v9" />,
  wide: <path d="M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7" />,
};
export type GlyphName = keyof typeof PATHS;

export const Glyph = ({ name, size = 14 }: { name: GlyphName; size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" aria-hidden>{PATHS[name]}</svg>
);
export const Tile = ({ name }: { name: GlyphName | "saphira" }) => <span className="tile" style={{ "--tile": `var(--tile-${name})` } as React.CSSProperties}>{name === "saphira" ? <Squirrel size={16} /> : <Glyph name={name} />}</span>;
