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

const MANY_LANGUAGES = / languages$| and /;
export const hasManyLanguages = (languages: string): boolean => MANY_LANGUAGES.test(languages);

/** Parts in several languages are never mixed up in silence, so none is opened before a person chooses. */
export const partToOpen = (parts: { name: string }[], languages: string): string => (parts.length === 1 || !hasManyLanguages(languages) ? parts[0]!.name : "");

/** The list only says what to watch. The licence itself is in the dataset's detail. */
export const warningOf = ({ gated, licence }: { gated: boolean; licence: { care: boolean; short: string } }): string => (gated ? "Asks for terms" : licence.care ? licence.short : "");
