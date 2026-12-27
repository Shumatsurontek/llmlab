"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { SentenceBox } from "@/components/drafts";
import { useStudio } from "@/lib/studio-context";

type Children = { children?: React.ReactNode };
const WAYS: [string, string, string, string][] = [
  ["Your conversations", "From LangSmith, or a chat file", "Closest to real use", "/traces/"],
  ["A public dataset", "From Hugging Face, with its answers", "Quick, but not your own messages", "/dataset/"],
];

/** The three ways to a new use case: a sentence, the person's own conversations, or a public dataset. */
export const Starts = ({ sentence, children }: Children & { sentence: string }) => (
  <div className="hello">
    <h2>What should your model learn to do?</h2>
    <SentenceBox start={sentence} focus />
    <h3 className="or">Or start from examples</h3>
    <div className="starts" style={{ "--starts": "148px minmax(0,1fr) auto" } as React.CSSProperties}>
      {WAYS.map(([name, what, why, href]) => <Link key={name} href={href}><span>{name}</span><span>{what}</span><span>{why}</span></Link>)}
    </div>
    {children}
  </div>
);

/** The use cases that come with the studio. A game opens on its result: its question is already answered. */
export function Examples() {
  const { studio, choose } = useStudio();
  const router = useRouter();
  const open = (id: string, path: string) => { choose(id); router.push(path); };
  const examples = [...(studio?.projects ?? []).filter((entry) => !entry.own).map((entry) => ({ ...entry, path: "/data/" })), ...(studio?.games ?? []).map((entry) => ({ ...entry, path: "/benchmark/" }))];
  return (
    <>
      <h3 className="or">Or look at an example</h3>
      <div className="starts" style={{ "--starts": "148px minmax(0,1fr)" } as React.CSSProperties}>
        {examples.map(({ id, name, goal, path }) => <button key={id} type="button" onClick={() => open(id, path)}><span>{name}</span><span>{goal}</span></button>)}
      </div>
    </>
  );
}
