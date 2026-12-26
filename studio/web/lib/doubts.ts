import type { Example } from "./types";

export type Doubt = "wrong" | "test" | "twice" | "unclear" | "form";
export const DOUBTS: Record<Doubt, string> = { wrong: "Answer may be wrong", test: "Already in a test", twice: "Written twice", unclear: "Meaning unclear", form: "Not in the right form" };
const ORDER = Object.keys(DOUBTS) as Doubt[];
const STARTS: [string, Doubt][] = [
  ["Claude thinks the answer is wrong", "wrong"], ["Same meaning as a test question", "test"], ["Too close to a test question", "test"], ["Duplicate message", "twice"], ["The answer alone doesn't say", "unclear"],
];

const kindOf = (problem: string): Doubt => STARTS.find(([start]) => problem.startsWith(start))?.[1] ?? "form";
const after = (problem: string) => (problem.includes(": ") ? problem.slice(problem.indexOf(": ") + 2) : "");

function reasonOf(problem: string): string {
  const said = after(problem);
  switch (kindOf(problem)) {
    case "wrong": return said || "Claude thinks the answer is wrong";
    case "test": return said ? `In a test: “${said}”` : "Almost the words of a test message";
    case "twice": return "Written twice";
    default: return problem;
  }
}

/** Why an example stays out. With several problems it counts once, under the one that needs the most judgement. */
export function doubtOf(example: Example): { kind: Doubt; reason: string; all: string } | null {
  if (example.problems.length === 0) return null;
  const sorted = [...example.problems].sort((a, b) => ORDER.indexOf(kindOf(a)) - ORDER.indexOf(kindOf(b)));
  return { kind: kindOf(sorted[0]!), reason: reasonOf(sorted[0]!), all: sorted.map(reasonOf).join("\n") };
}
export const byDoubt = (a: Example, b: Example) => ORDER.indexOf(doubtOf(a)?.kind ?? "form") - ORDER.indexOf(doubtOf(b)?.kind ?? "form");
