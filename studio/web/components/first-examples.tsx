"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { Bar, Button, ButtonLink, Empty, Notice } from "@/components/kit";
import { hrefOfDataset } from "@/components/pairs";
import { messageOf, post } from "@/lib/api";
import { count } from "@/lib/format";
import { useStudio } from "@/lib/studio-context";
import type { Project } from "@/lib/types";

export const claudeCanWrite = (project: Project) => project.writable && !project.stays_here;

/** Claude can't write more for a use case made from real data, so new examples come from where the first ones did. */
const NoneLeft = ({ dataset }: { dataset: string }) => (
  <Empty title="No example left" action={<ButtonLink kind="main" href={dataset ? hrefOfDataset(dataset) : "/start/"}>{dataset ? "Take others from the dataset" : "Bring other data"}</ButtonLink>}>
    None is approved or waiting for you. {dataset ? `They came from ${dataset}. Others make a new use case.` : "Other data makes a new use case."}
  </Empty>
);

/** Without examples yet: take the ones that come with the use case, or have Claude write some when it can. */
export function FirstExamples({ project }: { project: Project }) {
  const { reload, off } = useStudio();
  const router = useRouter();
  const [error, setError] = useState("");
  const { starters: ready, source } = project;
  const write = claudeCanWrite(project) && <ButtonLink kind={ready > 0 ? undefined : "main"} href="/new/">Write examples</ButtonLink>;
  const take = async () => {
    try {
      await post(`/projects/${project.id}/starters`);
      await reload();
      router.push("/new/?examples=0");
    } catch (problem) {
      setError(messageOf(problem));
    }
  };
  if (ready === 0 && !claudeCanWrite(project)) return <NoneLeft dataset={source.id ?? ""} />;
  return (
    <>
      {error && <Notice tone="error">{error}</Notice>}
      <Empty title="No examples yet" action={ready > 0 ? <Bar><Button kind="main" disabled={off} onClick={() => void take()}>Use the {count(ready)} ready examples</Button>{write}</Bar> : write}>
        {ready > 0 ? `This use case comes with ${count(ready)} examples, ${source.id ? `taken from ${source.id}` : "made by a program from ready patterns, without a model"}. They are free. You approve them before any training.` : `Claude writes the first ${count(project.default_examples)}. You approve them before any training.`}
      </Empty>
    </>
  );
}
