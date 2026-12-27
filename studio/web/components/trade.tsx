import { count, percent } from "@/lib/format";
import type { GainAndLoss } from "@/lib/types";

type Side = NonNullable<GainAndLoss["task"]>["after"];

function Line({ name, own, score, low, high }: Side & { name: string; own?: boolean }) {
  return (
    <div className="trade-row">
      <span>{name}</span>
      <div className="plot" data-own={own} role="img" aria-label={`${percent(score)}, 95% range ${percent(low)} to ${percent(high)}`}><i style={{ left: percent(low), right: percent(1 - high) }} /><b style={{ left: percent(score) }} /></div>
      <span className="num strong">{percent(score)}</span>
    </div>
  );
}

/** What a version gained and what it cost, on two charts: the two tests don't share a scale. */
export function Trade({ found: { version, task, general } }: { found: GainAndLoss }) {
  if (!task && !general) return null;
  return (
    <div className="trade">
      {task && <section><h3>{task.name}</h3><p className="small">{count(task.questions)} messages</p><div className="trade-rows"><Line name="Best prompt" {...task.before} /><Line name={`Version ${version}`} own {...task.after} /></div></section>}
      {general && (
        <section>
          <h3>General questions</h3><p className="small">{count(general.questions)}, on school science</p>
          <div className="trade-rows" data-guess="true" style={{ "--guess": general.guessing } as React.CSSProperties}><Line name="The original" {...general.before} /><Line name={`Version ${version}`} own {...general.after} /><span className="guess small">guessing, {percent(general.guessing)}</span></div>
        </section>
      )}
    </div>
  );
}
