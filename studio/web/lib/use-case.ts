import { useStudio } from "./studio-context";
import type { GradedAnswer } from "./types";

const ONLY: Record<string, string> = { emoji: "to answer in emoji", tool_call: "to call tools", sql: "to write SQL" };
type Expected = Pick<GradedAnswer, "test_meaning" | "test_reference">;
/** What changes on the pages from one use case to another: what is expected, who scores, and how much room an answer takes. */
export function useCase() {
  const { project } = useStudio();
  const short = project?.form === "emoji";
  const judged = project?.judged ?? true;
  return {
    short, judged,
    ruled: project?.ruled ?? false,
    only: ONLY[project?.form ?? ""] ?? "for what it learned",
    expected: judged ? "Expected meaning" : "Expected answer",
    expectedOf: (answer: Expected) => (judged ? answer.test_meaning : answer.test_reference),
    width: (usual: number | string, narrow?: number) => (short ? { width: usual, narrow } : { width: "21%" }),
    scoredBy: (reader: string) => (judged ? `Judged by ${reader}` : reader),
    half: judged ? " Half right means the judge hesitated between two meanings, and counts for half." : "",
  };
}
