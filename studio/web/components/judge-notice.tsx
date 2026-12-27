"use client";

import { ButtonLink, Notice } from "@/components/kit";
import type { Project } from "@/lib/types";

/** Before a run on free answers: whether the person has checked the judge that will score it. */
export function JudgeNotice({ project: { ruled, judge_check: check, judge_refusal: refusal } }: { project: Project }) {
  if (!ruled || (check?.ok && !refusal)) return null;
  return (
    <Notice tone="waits" action={<ButtonLink href="/judge/">{check ? "Change its rules" : "Check it"}</ButtonLink>}>
      {check ? `The judge agreed with you on only ${check.agreed} answers of ${check.of}. No run can start with these rules.` : refusal || "You haven't checked the judge of this use case. A run can start, and its score will say so."}
    </Notice>
  );
}
