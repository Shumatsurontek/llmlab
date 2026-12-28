"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Glyph } from "@/components/glyph";
import { Answer, Button, CodeBlock, Fold, Key, Note, Notice, Paragraph, Section, TextButton } from "@/components/kit";
import { Page } from "@/components/page";
import type { Judging } from "@/lib/judge";
import { plural } from "@/lib/format";
import type { JudgeApart, JudgeDesk } from "@/lib/types";

const CHECKED = 20;
const LEAST = 15;
const ENOUGH_NEW = 9;
const OTHER_REASON = "0";
const same = (a: string[], b: string[]) => a.length === b.length && a.every((rule, index) => rule === b[index]);
const filled = (rules: string[]) => rules.map((rule) => rule.trim()).filter(Boolean);
/** The same rules in another order, or typed another way, are the same rules. The server decides: this only hides the buttons. */
const alike = (rules: string[]) => [...new Set(rules.map((rule) => rule.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim()).filter(Boolean))].sort().join("\n");
const spoken = (seconds: number) => (seconds < 10 ? `${seconds.toFixed(1)} s` : `${Math.round(seconds)} s`);

type Said = { by: "customer" | "shop"; text: string; note?: string };
const Talk = ({ turns }: { turns: Said[] }) => (
  <div className="turns">{turns.map((turn, index) => <div key={index} className="turn" data-by={turn.by}>{turn.note && <span className="small">{turn.note}</span>}<p>{turn.text}</p></div>)}</div>
);

function RuleField({ number, value, onChange, onRemove }: { number: number; value: string; onChange: (value: string) => void; onRemove?: () => void }) {
  const field = useRef<HTMLTextAreaElement>(null);
  useLayoutEffect(() => {
    const area = field.current!;
    area.style.height = "auto";
    area.style.height = `${area.scrollHeight + 2}px`;
  }, [value]);
  return (
    <li>
      <span className="num" aria-hidden>{number}</span>
      <textarea ref={field} className="field" rows={1} maxLength={200} aria-label={`Rule ${number}`} value={value} onChange={(event) => onChange(event.target.value.replace(/\n/g, " "))} />
      {onRemove && <button type="button" className="icon-button" aria-label={`Remove rule ${number}`} onClick={onRemove}><Glyph name="cross" size={12} /></button>}
    </li>
  );
}

function inUse({ in_use: { check, refusal } }: JudgeDesk): string {
  if (!check && refusal) return "A check refused other rules, and nobody checked these. New runs wait until you check them.";
  if (!check) return "These rules are in use. You haven't checked the judge yet, and each score says so.";
  if (!check.ok) return `The judge agreed with you on only ${check.agreed} answers of ${check.of}, so new runs wait until its rules change.`;
  const counted = check.then ? `${check.then.agreed} new answers of ${check.then.of}, after its rules changed` : `${check.agreed} answers of ${check.of}`;
  return `These rules are in use. You checked the judge: it agreed with you on ${counted}.`;
}

/** The rules, and one real message to have in mind while writing them. */
function Rules({ desk, judging, leave }: { desk: JudgeDesk; judging: Judging; leave?: () => void }) {
  const [rules, setRules] = useState(desk.rules);
  const [shown, setShown] = useState(0);
  const kept = filled(rules);
  const used = same(kept, desk.in_use.rules);
  const read = (desk.checked || desk.stage === "check") && same(kept, desk.rules);
  const failed = desk.refused.some((old) => alike(old) === alike(kept));
  const passed = desk.passed.some((old) => alike(old) === alike(kept));
  const again = desk.checked && !read;
  const sample = desk.samples[shown % Math.max(1, desk.samples.length)];
  const missing = !desk.judge.here;
  const start = async () => { if (await judging.act("read", { rules: kept })) leave?.(); };
  return (
    <Page title="Judge" notices={<Problems desk={desk} judging={judging} />} actions={<>
      {leave && <Button onClick={leave}>{desk.stage === "check" ? "Go on with the check" : "Back to the result"}</Button>}
      {!used && !failed && (passed || desk.refused.length === 0) && <Button disabled={judging.busy || kept.length === 0} onClick={async () => { if (await judging.act("rules", { rules: kept })) leave?.(); }}>{passed ? "Use these rules" : "Use without checking"}</Button>}
      {!read && !failed && !missing && <Button kind="main" disabled={judging.busy || kept.length === 0 || desk.cannot !== ""} onClick={() => void start()}>{again ? `Read the ${CHECKED} again` : `Check ${CHECKED} answers`}</Button>}
    </>}>
      <Answer title="What makes an answer good?">A judge on this Mac reads each answer and checks your rules one by one. The answer counts when all of them hold.</Answer>
      {missing && <><Notice tone="waits">The judge isn&apos;t on this Mac yet. It is one file of {desk.judge.gb} GB, and you have {desk.judge.free_gb.toLocaleString("en")} GB free. Get it with this command, then come back.</Notice><CodeBlock>{desk.judge.command}</CodeBlock></>}
      {desk.cannot && <Notice tone="quiet">{desk.cannot}</Notice>}
      <div className="duo judge-rules">
        <section>
          <header className="section-head"><h2>Your rules</h2></header>
          <ol className="ruled">{rules.map((rule, index) => <RuleField key={index} number={index + 1} value={rule} onChange={(value) => setRules(rules.map((one, at) => (at === index ? value : one)))} onRemove={rules.length > 1 ? () => setRules(rules.filter((_, at) => at !== index)) : undefined} />)}</ol>
          {rules.length < desk.most_rules && <button type="button" className="plain add" onClick={() => setRules([...rules, ""])}>Add a rule</button>}
          <Note>{failed ? `${used ? `${inUse(desk)} ` : ""}These rules didn't pass your check. Change one first.` : used ? inUse(desk) : passed ? "Not in use now. They passed your check." : desk.refused.length > 0 ? "Not in use yet. A check refused other rules, so these need a check first." : `Not in use yet.${desk.versions > 0 ? ` When you use them, the judge reads the saved answers of your ${plural(desk.versions, "version")} again, so that every score follows the same rules.` : ""}`}</Note>
          <Note>Write each rule so that you could answer it by yes or no. The judge can be strict: “It gives a next step” also refuses an answer that needs none.</Note>
        </section>
        {sample && (
          <section className="tried">
            <header className="section-head"><h2>One of your examples</h2>{desk.samples.length > 1 && <button type="button" className="plain" onClick={() => setShown(shown + 1)}>Another example</button>}</header>
            <Talk turns={[{ by: "customer", text: sample.question }, { by: "shop", text: sample.right, note: "The right answer" }]} />
            <Note>The judge sees the message, this right answer, the answer of a model and your rules. It never knows which model wrote it.</Note>
          </section>
        )}
      </div>
      <TheJudge desk={desk} />
    </Page>
  );
}

const Problems = ({ desk, judging }: { desk: JudgeDesk; judging: Judging }) => (
  <>{judging.error && <Notice tone="error">{judging.error}</Notice>}{!judging.error && desk.reason && <Notice tone="waits">{desk.reason}</Notice>}</>
);

function Check({ desk, judging, pause }: { desk: JudgeDesk; judging: Judging; pause: () => void }) {
  const card = desk.card!;
  const { act, busy } = judging;
  const [asking, setAsking] = useState(false);
  useEffect(() => setAsking(false), [card.id]);
  const says = useCallback((word: "yes" | "no" | "skip", rule: number | null = null) => { if (!busy) void act("answer", { card: card.id, says: word, rule }); }, [act, busy, card.id]);
  const first = card.number === 1;
  const back = useCallback(() => { if (asking) setAsking(false); else if (!first && !busy) void act("back"); }, [act, asking, busy, first]);
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      const at = event.target as HTMLElement;
      if (event.metaKey || event.ctrlKey || event.altKey || event.repeat || at.closest("textarea, input, [role=dialog], [role=menu]")) return;
      const key = event.key.toLowerCase();
      if (event.key === "ArrowLeft") back();
      else if (asking && key === OTHER_REASON) says("no");
      else if (asking && Number(key) >= 1 && Number(key) <= desk.rules.length) says("no", Number(key));
      else if (!asking && key === "y") says("yes");
      else if (!asking && key === "n") setAsking(true);
      else if (!asking && key === "s") says("skip");
    };
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  }, [asking, back, desk.rules.length, says]);
  const earlier: Said[] = card.history.map((turn) => ({ by: turn.role === "assistant" ? "shop" : "customer", text: turn.content }));
  return (
    <Page title="Judge" notices={<Problems desk={desk} judging={judging} />} actions={<Button onClick={pause}>Finish later</Button>}>
      <div className="judge">
        <h2>{asking ? "Which rule does it break?" : "Would you send this answer?"}</h2>
        <p className="note num" aria-live="polite">{desk.fresh ? "New answer" : "Answer"} {card.number} of {card.of}. The judge has already read them. You see its opinion at the end.</p>
        <div className="progress" role="progressbar" aria-label="Answers checked" aria-valuenow={card.number - 1} aria-valuemin={0} aria-valuemax={card.of}><i style={{ width: `${((card.number - 1) / card.of) * 100}%` }} /></div>
        <Talk turns={[...earlier, { by: "customer", text: card.question }, { by: "shop", text: card.answer }]} />
        {asking ? (
          <div className="breaks">
            {desk.rules.map((rule, index) => <button key={rule} type="button" disabled={busy} onClick={() => says("no", index + 1)}><Key>{index + 1}</Key><span>{rule}</span></button>)}
            <button type="button" disabled={busy} onClick={() => says("no")}><Key>{OTHER_REASON}</Key><span>Another reason, not in my rules</span></button>
          </div>
        ) : (
          <div className="buttons">
            <Button disabled={busy} onClick={() => says("yes")}>Yes, send it <Key>Y</Key></Button>
            <Button disabled={busy} onClick={() => setAsking(true)}>No <Key>N</Key></Button>
            <button type="button" className="plain" disabled={busy} onClick={() => says("skip")}>Can&apos;t tell <Key>S</Key></button>
          </div>
        )}
        {(asking || !first) && <p className="back"><button type="button" className="plain" onClick={back}>Go back <Key>←</Key></button></p>}
        {card.right && <Fold key={card.id} title="The right answer in your examples"><Paragraph>{card.right}</Paragraph></Fold>}
      </div>
    </Page>
  );
}

function told(desk: JudgeDesk): { title: string; text: string } {
  const { agreed, of, enough, complete, ok, too_kind, too_strict } = desk.result!;
  if (desk.fresh) return {
    title: `${ok ? "The new rules hold" : "Not ready"}: the judge agrees on ${agreed} of ${of} new answers`,
    text: !complete ? `You could tell for only ${of}. This check needs all 10.` : ok ? "You hadn't seen them when you changed the rules. This is a check of the judge, not its accuracy." : `It needs ${ENOUGH_NEW}, because luck alone gives 8 or more about one time in twenty.`,
  };
  if (desk.again && complete && agreed < enough) return { title: `Not ready: with the new rules, it agrees on ${agreed} of these ${of}`, text: `It needs ${enough} of ${of} before 10 new ones. Change a rule, then read them again.` };
  if (desk.again) return {
    title: `With the new rules, it agrees on ${agreed} of these ${of}`,
    text: "You wrote the rules while looking at these answers, so this isn't a proof. Check 10 new ones to be sure.",
  };
  if (!complete) return { title: `You could tell for only ${plural(of, "answer")}`, text: `A check needs ${LEAST} at least. Read a few more before you trust this judge.` };
  const lean = too_kind + too_strict === 0 ? "" : too_kind > too_strict ? ` It let ${too_kind} pass that you refused, so its scores may be a little high.` : too_strict > too_kind ? ` It refused ${too_strict} that you would send, so its scores may be a little low.` : " Its mistakes go both ways.";
  if (ok) return { title: `The judge agrees with you on ${agreed} answers of ${of}`, text: `This is a check, not its accuracy: half of the ${CHECKED} were answers it refused, which isn't the usual share.${lean}` };
  return { title: `Not ready: the judge agrees with you on ${agreed} answers of ${of}`, text: `By luck alone it would agree on about half, because half of the ${CHECKED} passed and half didn't. It needs ${enough} of ${of}.${lean}` };
}

function Verdict({ rows, rules }: { rows: JudgeApart[]; rules: string[] }) {
  const mine = (row: JudgeApart) => (row.you === "yes" ? "" : row.your_rule ? (rules.includes(row.your_rule) ? `, rule ${rules.indexOf(row.your_rule) + 1}` : ", a rule that changed") : ", another reason");
  return (
    <div className="table-box">
      <table className="table apart" aria-label="Where you disagree" style={{ "--table-least": 0 } as React.CSSProperties}>
        <colgroup><col /><col style={{ width: 150 }} /><col style={{ width: 150 }} /></colgroup>
        <thead><tr><th scope="col">Message and answer</th><th scope="col">You would send it</th><th scope="col">The judge</th></tr></thead>
        <tbody>{rows.map((row) => (
          <tr key={row.question}>
            <td><span className="quiet">{row.question}</span><span>{row.answer}</span></td>
            <td><b>{row.you === "yes" ? "Yes" : "No"}</b>{mine(row)}</td>
            <td><b>{row.broken.length === 0 ? "Yes" : "No"}</b>{row.broken.length > 0 && `, rule ${row.broken.join(" and ")}`}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

function Result({ desk, judging, change }: { desk: JudgeDesk; judging: Judging; change: () => void }) {
  const { act, busy } = judging;
  const result = desk.result!;
  const chosen = desk.chosen!;
  const { title, text } = told(desk);
  const proof = desk.again && !desk.fresh && !(result.complete && result.agreed < result.enough);
  const more = !desk.fresh && !desk.again && !result.complete;
  const main = proof ? <Button kind="main" disabled={busy} onClick={() => void act("new")}>Check 10 new ones</Button>
    : more ? <Button kind="main" disabled={busy} onClick={() => void act("more")}>Read a few more</Button>
    : result.ok ? <Button kind="main" disabled={busy} onClick={() => void act("use")}>Use this judge</Button>
    : <Button kind="main" onClick={change}>Change the rules</Button>;
  const half = desk.fresh ? 5 : 10;
  return (
    <Page title="Judge" notices={<Problems desk={desk} judging={judging} />} actions={<><Button disabled={busy} onClick={() => void act("over")}>Start over</Button>{main}</>}>
      <Answer title={title}>{text}</Answer>
      {result.ok && desk.versions > 0 && !same(desk.rules, desk.in_use.rules) && <Note>When you use it, the judge reads the saved answers of your {plural(desk.versions, "version")} again. Their scores change together at the end.</Note>}
      {result.apart.length > 0 && !more && (
        <Section title="Where you disagree" aside={(result.ok || proof || more) && <Button onClick={change}>Change the rules</Button>}>
          <Verdict rows={result.apart} rules={desk.rules} />
          {!proof && <Note>If the judge is right, leave the rule as it is. If you are, make the rule say it: the judge then reads the answers again.</Note>}
        </Section>
      )}
      <Fold title={`How the ${desk.fresh ? 10 : CHECKED} were chosen`}>
        <Paragraph>The judge read {chosen.read} answers first, and {chosen.passed} passed. The studio drew {half} that passed and {half} that didn&apos;t{desk.fresh ? ", none that you had seen," : ""} then mixed them. {chosen.by_model > 0 && `${chosen.model}, before any training, wrote ${chosen.by_model} of them.`} {chosen.by_data > 0 && `The other ${chosen.by_data} come from your examples: a right answer, or the answer to another message.`} None comes from a test. So the count checks the judge. It doesn&apos;t say how often it is right on ordinary answers.</Paragraph>
      </Fold>
      <TheJudge desk={desk} />
    </Page>
  );
}

const TheJudge = ({ desk }: { desk: JudgeDesk }) => (
  <Fold title="The judge">
    <Paragraph>{desk.judge.name}. Free, and nothing is sent. It sees the message, the right answer, the model&apos;s answer and your rules, never which model wrote it. The same judge and the same rules score every version, so their scores can be compared.{desk.seconds !== null && ` It took ${spoken(desk.seconds)} for each answer here.`}</Paragraph>
  </Fold>
);

function Working({ desk, judging }: { desk: JudgeDesk; judging: Judging }) {
  const scoring = desk.stage === "scoring";
  return (
    <Page title="Judge" notices={<Problems desk={desk} judging={judging} />} actions={<Button disabled={judging.busy} onClick={() => void judging.act("stop")}>Stop</Button>}>
      <Answer title={scoring ? "The judge reads every version again" : desk.checked ? "The judge is reading the answers again" : "The judge is reading"}>
        {scoring ? "The old scores stay on the pages until the last answer is read. Then they all change together." : desk.checked ? "Your own answers don't change." : `A model writes answers to messages of your examples, then the judge reads them. You get ${CHECKED} to check.`} You can leave this page.
      </Answer>
      <Note>{desk.phase || "Waiting for this Mac to be free"}</Note>
    </Page>
  );
}

/** What makes an answer good, and how far the judge agrees with the person on it. */
export function Judge({ judging }: { judging: Judging }) {
  const desk = judging.desk!;
  const [writing, setWriting] = useState(false);
  const { stage } = desk;
  if (judging.working) return <Working desk={desk} judging={judging} />;
  if (stage === "rules" || writing) return <Rules key={desk.rules.join("\n")} desk={desk} judging={judging} leave={stage === "rules" ? undefined : () => setWriting(false)} />;
  if (stage === "check") return <Check desk={desk} judging={judging} pause={() => setWriting(true)} />;
  return <Result desk={desk} judging={judging} change={() => setWriting(true)} />;
}
export const NoRules = ({ judged }: { judged: boolean }) => <Answer title={judged ? "This use case has no rules to write" : "Code scores this use case"}>{judged ? "A model reads the meaning of each answer, and code checks its form. Your own rules are for free answers." : "It compares each answer with the right one, so there is no judge to check."} <TextButton onClick={() => window.history.back()}>Go back</TextButton></Answer>;
