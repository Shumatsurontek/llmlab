"use client";

import { ButtonLink, Group, Notice, Paragraph } from "@/components/kit";
import type { Project } from "@/lib/types";

/** Before a run on free answers: whether the person has checked the judge that will score it. */
export function JudgeNotice({ project: { ruled, judge_check: check, judge_refusal: refusal } , row }: { project: Project; row?: boolean }) {
  if (!ruled || (check?.ok && !refusal)) return null;
  const blocks = Boolean(check || refusal);
  if (row) return blocks ? null : <Group title="Judge" changed={false} value="Not checked by you yet. A run can start, and its score will say so"><Paragraph>A judge on this Mac reads each answer. You say if you agree with it on 20 of them.</Paragraph><div className="buttons end"><ButtonLink href="/judge/">Check it</ButtonLink></div></Group>;
  return (
    <Notice tone="waits" action={<ButtonLink href="/judge/">{check ? "Change its rules" : "Check it"}</ButtonLink>}>
      {check ? `The judge agreed with you on only ${check.agreed} answers of ${check.of}. No run can start with these rules.` : refusal || "You haven't checked the judge of this use case. A run can start, and its score will say so."}
    </Notice>
  );
}
