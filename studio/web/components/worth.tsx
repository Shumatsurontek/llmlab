import { Button, Note, Notice, OutLink, Paragraph, Section } from "@/components/kit";
import { lasts } from "@/lib/format";
import { againSaid, alreadySaid, cutsOf, leftSaid, NOT_MEASURED, speedSaid, testSaid } from "@/lib/worth";
import type { usePrompts } from "@/lib/use-prompts";

/** What the original already does, beside the price. It informs and never blocks: the decision is the person's. */
export function Worth({ prompts, off, model, dataVersion }: { prompts: ReturnType<typeof usePrompts>; off: boolean; model: string; dataVersion: number | undefined }) {
  const { benchmark, check, busy, scored, failed, error, act } = prompts;
  if (error) return <Notice tone="error">{error}</Notice>;
  if (benchmark && scored) {
    const said = againSaid(benchmark, model, dataVersion);
    return said.length > 0 && <Section title="So far">{said.map((one) => <Paragraph key={one}>{one}</Paragraph>)}<Note><OutLink href="/benchmark/">See the scores and the best prompt</OutLink></Note></Section>;
  }
  if (!check) return null;
  const { result } = check;
  if (busy) return <Notice tone="waits">The original is still being measured without training: {leftSaid(check)}. Its score says how much a training can win, so wait for it if you can.</Notice>;
  if (!result) return (
    <Section title="Without training">
      <Paragraph>{NOT_MEASURED}</Paragraph>
      {(failed || (check.status === "stopped" && check.reason)) && <Notice tone="error">{failed || check.reason}</Notice>}
      {check.cannot ? <Note>{check.cannot}</Note> : <div className="buttons"><Button disabled={off} onClick={() => void act("")}>Measure it first</Button><span className="quiet">Free, on this Mac, {lasts(check.estimate)}</span></div>}
    </Section>
  );
  return (
    <Section title="Without training">
      <Paragraph>{alreadySaid(result)}</Paragraph>
      {[testSaid(result, check.test), speedSaid(result), cutsOf(result)].filter(Boolean).map((said) => <Paragraph key={said}>{said}</Paragraph>)}
      {(check.old || check.simulated) && <Note>{[check.old && "The examples changed since this measure.", check.simulated && "Simulated: these scores are made up."].filter(Boolean).join(" ")}</Note>}
    </Section>
  );
}
