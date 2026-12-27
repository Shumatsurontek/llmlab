type Room = "room" | "little" | "unclear";
type Prompt = { system: string; examples: [string, string][] };

/** What the best set-up leaves to win. It never promises what a training would do. */
export function leftToWin(room: Room, original: boolean): string {
  if (room === "room") return "At least ten points are left to win.";
  if (room === "unclear") return "There may be ten points left to win, or fewer.";
  return `Fewer than ten points are left to win: you can stop here${original ? "" : " and use it"}.`;
}

/** The instruction, then its examples, as one text to paste elsewhere. */
export const promptText = ({ system, examples }: Prompt): string => [system, ...examples.map(([message, answer]) => `Message: ${message}\nAnswer: ${answer}`)].filter(Boolean).join("\n\n");

const ADDRESS = /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/datasets\/([\w.-]+(?:\/[\w.-]+)?)|^([\w.-]+\/[\w.-]+)$/i;
/** The dataset named by an address, or by "owner/name". Empty for other words. */
export const addressIn = (text: string): string => { const found = ADDRESS.exec(text.trim()); return found?.[1] ?? found?.[2] ?? ""; };

const LEAST_LETTERS = 5;
const rootsOf = (text: string) => text.toLowerCase().split(/[^\p{L}]+/u).filter((word) => word.length >= LEAST_LETTERS).map((word) => word.replace(/s$/, ""));
/** True when a checked dataset shares a subject word with the search: a verb alone would bring any of them. */
export const isAbout = (dataset: string, words: string[]): boolean => { const known = new Set(rootsOf(dataset)); return words.flatMap(rootsOf).some((word) => known.has(word)); };

type Copy = { same: string; warned: boolean; downloads: number };
/** One entry for each dataset, with its identical copies. The first is one whose licence has no warning, then the most downloaded. The group keeps the place of the first one found. */
export function together<T extends Copy>(entries: T[]): { first: T; copies: T[] }[] {
  const groups = new Map<string | T, T[]>();
  for (const entry of entries) groups.set(entry.same || entry, [...(groups.get(entry.same || entry) ?? []), entry]);
  return [...groups.values()].map((group) => {
    const [first, ...copies] = [...group].sort((a, b) => Number(a.warned) - Number(b.warned) || b.downloads - a.downloads);
    return { first: first!, copies };
  });
}

export const SILENT = "Hugging Face didn't answer";
/** The results without an example, by what can be done: choose their columns, read them again, or nothing. */
export function withoutExample<T extends { why: string; columns: string[]; line: unknown }>(read: T[]) {
  const without = read.filter((entry) => !entry.line);
  return {
    toChoose: without.filter((entry) => entry.columns.length > 0),
    late: without.filter((entry) => entry.why === SILENT),
    unread: without.filter((entry) => entry.columns.length === 0 && entry.why !== SILENT),
  };
}
