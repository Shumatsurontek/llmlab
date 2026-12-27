import { Reply } from "@/components/kit";
import { Painting } from "@/components/painting";
import type { Curve } from "@/lib/curves";
import { useCase } from "@/lib/use-case";

type Children = { children?: React.ReactNode };

/** The landscape of a training, uncovered as the steps go by. Without the painting it is a plain bar. */
export function Band({ curve, total, version }: { curve: Curve; total: number; version?: number }) {
  const part = (curve.steps.at(-1)?.step ?? 0) / Math.max(1, total);
  return <div className="band" style={{ "--done": `${part * 100}%` } as React.CSSProperties}><i />{version !== undefined && <Painting kind="band" curve={curve} total={total} seed={version} sun={null} part={part} />}</div>;
}
export const State = ({ children }: Children) => <section className="state">{children}</section>;
export const Headline = ({ children }: Children) => <h2 className="headline" aria-live="polite">{children}</h2>;
export const Live = ({ chart, beside }: { chart: React.ReactNode; beside: React.ReactNode }) => <div className="live" data-steps="true"><section>{chart}</section><section>{beside}</section></div>;
export const LiveFacts = ({ items }: { items: [string, string][] }) => <dl className="live-facts num">{items.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>;

type Item = { question: string; answer: string };
/** The same messages at one step, with what the model said before training. */
export function Says({ title, answers, before }: { title: string; answers: Item[]; before?: Item[] }) {
  const { short } = useCase();
  return (
    <>
      <h2>{title}</h2>
      <ol className="says">
        {answers.map(({ question, answer }, index) => {
          const was = before?.[index]?.answer;
          return (
            <li key={question}>
              <p className="bubble">{question}</p>
              <p className="said" data-long={!short || undefined}><span className="quiet" data-tip={was}>{was === undefined ? "" : was === answer ? "Same as before" : `Was ${was}`}</span><Reply>{answer}</Reply></p>
            </li>
          );
        })}
      </ol>
    </>
  );
}
