import { Reply } from "@/components/kit";
import { Glyph, type GlyphName } from "@/components/glyph";
import { Squirrel } from "@/components/squirrel";
import { Painting, useCurve } from "@/components/painting";
import { percent } from "@/lib/format";
import { useCase } from "@/lib/use-case";
import type { BenchmarkLine } from "@/lib/types";

type Children = { children?: React.ReactNode };
/** The sun stays right of the card that covers the bottom left of the painting. */
const CLEAR_OF_THE_CARD = 0.8;

export function Painted({ version }: { version: BenchmarkLine }) {
  const curve = useCurve(version.pipeline_id, version.loop);
  const total = version.steps ?? 0;
  return <div className="painted"><Painting kind="scene" curve={curve} total={total} seed={version.version ?? 1} sun={Math.max(version.kept_step ?? 0, Math.round(total * CLEAR_OF_THE_CARD))} /></div>;
}
/** Without a version there is no painting, and the page closes the space it would take. */
export const Way = ({ plain, title, action, children }: Children & { plain: boolean; title: string; action: React.ReactNode }) => (
  <section className="way" style={plain ? ({ "--painting": 0 } as React.CSSProperties) : undefined}>
    <div className="sitting" aria-hidden><Squirrel size={92} /></div>
    <div className="way-head"><h1 className="headline" tabIndex={-1}>{title}</h1>{action}</div>
    {children}
  </section>
);
export const Columns = ({ plain, children }: Children & { plain: boolean }) => <div className="home-cols" style={plain ? ({ "--painting": 0 } as React.CSSProperties) : undefined}>{children}</div>;

export type Done = { icon: GlyphName; text: React.ReactNode; cost: string; now?: boolean };
const SAID: Partial<Record<GlyphName, string>> = { check: "Done", eye: "Waiting for you", dots: "In progress", cross: "Stopped" };
export const Work = ({ title, items }: { title: string; items: Done[] }) => (
  <>
    <h2>{title}</h2>
    <ol className="work num">
      {items.map((item, index) => <li key={index} data-now={item.now}><Glyph name={item.icon} /><span><span className="sr-only">{SAID[item.icon]}: </span>{item.text}</span>{item.cost && <span className="quiet">{item.cost}</span>}</li>)}
    </ol>
  </>
);

type Line = { id: number; answer: string; question: string; kind: string };
export function Samples({ title, lines }: { title: string; lines: Line[] }) {
  const { short } = useCase();
  return (
    <>
      <h2 className="doubts-title">{title}</h2>
      <ul className="doubts">
        {lines.map((line) => <li key={line.id} data-long={!short}><Reply>{line.answer}</Reply><span data-tip={line.question}>{line.question}</span><span className="quiet">{line.kind}</span></li>)}
      </ul>
    </>
  );
}

export const Big = ({ value, children }: Children & { value: string }) => <p className="big num"><b>{value}</b><span className="quiet">{children}</span></p>;
type Racer = { name: string; own: boolean; score: number; low: number; high: number; each: string };
export const Race = ({ racers }: { racers: Racer[] }) => (
  <div className="race num">
    {racers.map(({ name, own, score, low, high, each }) => {
      const range = `95% range, ${percent(low)} to ${percent(high)}`;
      return (
        <div key={name} data-own={own}>
          <span>{name}</span><span className="quiet">{!own && `${percent(score)}, `}{each} each</span>
          <span className="lane" role="img" aria-label={range} data-tip={range} data-tip-always><i style={{ width: `${score * 100}%` }} /><u style={{ left: `${low * 100}%`, width: `${(high - low) * 100}%` }} /></span>
        </div>
      );
    })}
  </div>
);
export const Buttons = ({ children }: Children) => <div className="buttons">{children}</div>;
