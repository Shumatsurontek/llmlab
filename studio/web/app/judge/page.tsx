"use client";

import { Loading, Notice } from "@/components/kit";
import { Judge, NoRules } from "@/components/judge";
import { Page } from "@/components/page";
import { useJudge } from "@/lib/judge";
import { useStudio } from "@/lib/studio-context";

function Held({ project }: { project: string }) {
  const judging = useJudge(project);
  if (judging.desk) return <Judge judging={judging} />;
  return <Page title="Judge">{judging.error ? <Notice tone="error">{judging.error}</Notice> : <Loading />}</Page>;
}

export default function JudgePage() {
  const { project } = useStudio();
  if (!project) return <Page title="Judge"><Loading /></Page>;
  return project.ruled ? <Held key={project.id} project={project.id} /> : <Page title="Judge"><NoRules judged={project.judged} /></Page>;
}
