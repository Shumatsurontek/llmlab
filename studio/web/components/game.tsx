"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { ChevronDown } from "lucide-react";
import { useState } from "react";
import { Big, Buttons, Columns, Race, Way } from "@/components/home";
import { Answer, Axis, Bar, Button, ButtonLink, Cell, Choices, Confirm, CopyButton, Empty, Facts, Fold, Loading, Note, Notice, OutLink, Pair, Paragraph, PickCell, Picker, Plot, Row, Section, Table } from "@/components/kit";
import { Page } from "@/components/page";
import { Replay } from "@/components/replay";
import { messageOf, post, remove } from "@/lib/api";
import { count, day, inPoints, percent, plural, size } from "@/lib/format";
import type { SavedGame } from "@/lib/replay";
import { useGame, useStudio } from "@/lib/studio-context";
import type { GameResult, GameScore, Lesson } from "@/lib/types";
import { useLoaded } from "@/lib/use-loaded";

type Own = { result: GameResult };
type Lessons = { games: Lesson[]; total: number; pages: number; depths: number[] };
const BEST = "Best prompt";
const NAMES = { original: "Original, best prompt", trained: "Trained" };
const TEACHER = { trained: "Perfect player" };
const LESSON = 2;
const dateOf = (iso: string) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
const of = (score: GameScore) => `${score.won} of ${score.of}`;

function titleOf({ scores, games, playing }: GameResult): string {
  if (playing !== null) return `Played ${playing} of ${games}`;
  if (scores.trained) return `Trained, the model wins ${of(scores.trained)} games.${scores.original ? ` With the best prompt, it won ${scores.original.won}.` : ""}`;
  return scores.original ? `With the best prompt, the model wins ${of(scores.original)} games` : "Not played yet";
}

/** The version trained outside the studio comes in with one click, and nothing of the person's changes before. */
function useVersion(result: GameResult) {
  const { reload } = useGame();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const change = async (ask: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    try {
      await ask();
      await reload();
    } catch (problem) {
      setError(messageOf(problem));
    }
    setBusy(false);
  };
  const path = `/games/${result.id}/version`;
  return { busy, error, add: () => change(() => post(path)), erase: () => change(() => remove(path)) };
}

const originOf = ({ version }: GameResult) => `Trained outside the studio with the same method, on ${dateOf(version.trained_on)}.`;

function Offer({ result, desk, main }: Own & { desk: ReturnType<typeof useVersion>; main?: boolean }) {
  const { version } = result;
  if (version.state === "absent") return <Note>Its file isn&apos;t on this Mac. Its scores and its games are here to read.</Note>;
  return (
    <>
      <Buttons><Button kind={main ? "main" : undefined} disabled={desk.busy} onClick={() => void desk.add()}>{desk.busy ? "Copying the file" : "Add this version"}</Button></Buttons>
      <Note>It takes {size(version.file_bytes)} on this Mac, in the studio&apos;s own folder.</Note>
    </>
  );
}

function Home({ result }: Own) {
  const desk = useVersion(result);
  const { scores, each_seconds: each, version } = result;
  const racers = (["trained", "original"] as const).flatMap((side) => {
    const score = scores[side];
    return score ? [{ name: side === "trained" ? "Trained" : `${BEST}, same model`, own: side === "trained", score: score.won / score.of, low: score.low, high: score.high, each: `${each[side]!.toFixed(1)} s each` }] : [];
  });
  return (
    <>
      <Way plain title={result.goal} action={<ButtonLink kind="main" href="/benchmark/">Watch a game</ButtonLink>}>
        <Note>An agent works in turns: it uses a tool, the game answers, it decides again. Here it must make an item from others, and find the recipes by itself.</Note>
      </Way>
      <Columns plain>
        <section>
          <h2>Games won</h2>
          {scores.trained && <Big value={percent(scores.trained.won / scores.trained.of)}>{of(scores.trained)} games it had never seen</Big>}
          <Race racers={racers} />
          <Note>{result.note}</Note>
          <Buttons><ButtonLink href="/data/">See the {count(result.training.games)} games it learned from</ButtonLink></Buttons>
        </section>
        <section>
          <h2>{version.state === "here" ? "Version 1" : "The version behind this result"}</h2>
          <Note>{result.model_name}. {originOf(result)}</Note>
          {desk.error && <Notice tone="error">{desk.error}</Notice>}
          {version.state === "here" ? <Buttons><ButtonLink href="/models/">Open it in Models</ButtonLink></Buttons> : <Offer result={result} desk={desk} />}
        </section>
      </Columns>
    </>
  );
}

const Depths = ({ result: { depths, scores } }: Own) => (
  <div className="section depths">
    <Table label="Games won by recipe depth" least={0} columns={[{ label: "Recipe depth", width: 120 }, { label: <Axis />, name: "Share of games won" }, ...(scores.original ? [{ label: BEST, width: 112, end: true }] : []), ...(scores.trained ? [{ label: "Trained", width: 96, end: true }] : [])]}>
      {depths.map(({ depth, original, trained }) => {
        const shown = [original, trained].flatMap((score) => (score ? [{ value: score.won / score.of, low: score.low, high: score.high, own: score === trained }] : []));
        const said = [original && `${BEST} ${of(original)}, 95% range ${percent(original.low)} to ${percent(original.high)}`, trained && `Trained ${of(trained)}, ${percent(trained.low)} to ${percent(trained.high)}`].filter(Boolean).join(". ");
        return <Row key={depth}><Cell num>{depth}</Cell><td><Pair label={said} scores={shown} /></td>{original && <Cell end num>{of(original)}</Cell>}{trained && <Cell end num strong>{of(trained)}</Cell>}</Row>;
      })}
    </Table>
  </div>
);

type Listed = GameResult["list"][number];
const GROUPS: [string, (entry: Listed) => boolean][] = [
  ["Won by the trained model only", ({ original, trained }) => trained === true && original === false], ["Won by both", ({ original, trained }) => trained === true && original === true],
  ["Won by the best prompt only", ({ original, trained }) => trained === false && original === true], ["Lost by both", ({ original, trained }) => trained === false && original === false],
  ["Won", ({ original, trained }) => (trained === null || original === null) && Boolean(trained ?? original)], ["Lost", ({ original, trained }) => (trained === null || original === null) && !(trained ?? original)],
];
/** The games of the benchmark, by who won them. */
function GamePicker({ list, value, onChange }: { list: Listed[]; value: string; onChange: (id: string) => void }) {
  const groups = GROUPS.map(([label, belongs]) => ({ label, options: list.flatMap((entry, index) => (belongs(entry) ? [{ value: entry.id, label: `Game ${index + 1}, depth ${entry.depth}` }] : [])) })).filter(({ options }) => options.length > 0);
  return (
    <span className="select">
      <select className="field" aria-label={`All ${list.length} games`} value={value} onChange={(event) => onChange(event.target.value)}>
        {groups.map(({ label, options }) => <optgroup key={label} label={label}>{options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}</optgroup>)}
      </select>
      <ChevronDown size={14} aria-hidden />
    </span>
  );
}

function Played({ result }: Own) {
  const asked = useSearchParams().get("game");
  const { list, first, guesses, id } = result;
  const start = list.find((entry) => entry.id === asked)?.id ?? first.won ?? first.lost ?? list[0]!.id;
  const [chosen, setChosen] = useState(start);
  const { data, error } = useLoaded<SavedGame>(`/games/${id}/tests/${chosen}`);
  const [shown, setShown] = useState<SavedGame | null>(null);
  if (data && data !== shown) setShown(data);
  if (!shown) return error ? <Notice tone="error">{error}</Notice> : <Loading />;
  const ends = [["A game it wins", first.won], ["A game it loses", first.lost]] as const;
  const picks = (
    <>
      <div className="switch" role="group" aria-label="Game">{ends.map(([label, game]) => game && <button key={label} type="button" aria-pressed={game === chosen} onClick={() => setChosen(game)}>{label}</button>)}</div>
      <GamePicker list={list} value={chosen} onChange={setChosen} />
    </>
  );
  return (
    <>
      {error && <Notice tone="error">{error}</Notice>}
      <Replay key={shown.id} title="Turn by turn" game={shown} names={NAMES} picks={picks}>
        {guesses && guesses.lost > 0 && <p className="text-block found">The trained model tried an item without asking for its recipe in {guesses.lost_after_a_guess || "none"} of the {plural(guesses.lost, "game")} it lost, and in {guesses.won_after_a_guess || "none"} of the {guesses.won} it won.</p>}
      </Replay>
    </>
  );
}

/** The training that the studio did itself. Its games aren't those above, so the two never share a table. */
function Through({ through, result }: Own & { through: NonNullable<GameResult["through"]> }) {
  const { scores, against_original: gained, against_outside: behind, deepest } = through;
  const share = (score: GameScore) => score.won / score.of;
  const rows = [["Trained by the studio", scores.trained], ["Trained outside the studio", scores.outside], ["Original", scores.original]] as const;
  const best = Math.max(...rows.map(([, score]) => share(score)));
  const between = ({ low, high }: { low: number; high: number }) => `95% range ${inPoints(low)} to ${inPoints(high)}`;
  return (
    <Section title={`Trained by the studio, the model wins ${of(scores.trained)}`}>
      <Note>These are {scores.trained.of} other games, made by code. {scores.trained.won >= through.needed ? `The bar, set before the training, was ${through.needed}: it passes by ${plural(scores.trained.won - through.needed, "game")}.` : `The bar, set before the training, was ${through.needed}: it doesn't pass.`}</Note>
      <Table label="Games won by the training done in the studio" least={0} columns={[{ label: "Model", width: 208, narrow: 116 }, { label: <Axis />, name: "Share of games won" }, { label: "Games won", width: 96, narrow: 90, end: true }]}>
        {rows.map(([name, score]) => <Row key={name}><Cell wrap strong={score === scores.trained}>{name}</Cell><td><Plot value={share(score)} low={score.low} high={score.high} best={best} own={score === scores.trained} /></td><Cell end num strong={score === scores.trained}>{of(score)}</Cell></Row>)}
      </Table>
      <Note>Training adds {inPoints(gained.gain)} points, {between(gained)}. The weak point is the deepest recipes: {of(deepest)} at depth {deepest.depth}.</Note>
      <Note>It scores {inPoints(Math.abs(behind.gain))} points lower than the version trained outside, {between({ low: Math.abs(behind.high), high: Math.abs(behind.low) })}. The studio used {count(through.games)} games {through.passes} times, the other {count(result.training.games)} games once, so this doesn&apos;t tell whether the trainer or the data is the cause.</Note>
    </Section>
  );
}

function Results({ result }: Own) {
  const { scores, versus, version, benchmark, training } = result;
  const waits = result.playing !== null || !(scores.original || scores.trained);
  const chance = version.general_low < 0 && version.general_high > 0;
  return (
    <Page title="Benchmark">
      <Answer title={titleOf(result)}>{waits ? (result.playing === null ? "The scores and the games appear here once a model has played." : "The results come when every game is over.") : "An agent works in turns: it uses a tool, the game answers, it decides again. Here it must make an item."}</Answer>
      {!waits && (
        <>
          <Depths result={result} />
          <Note>{result.note}{versus && ` Game by game, training wins ${versus.better} that the best prompt lost, and loses ${versus.worse || "none"} that it won.`}</Note>
          <Played result={result} />
          {result.through && <Through result={result} through={result.through} />}
          {scores.trained && <Fold title="What this test shows">
            <Paragraph>{result.model_name} learned this game by copying a perfect player, on {count(training.games)} games of the same kind with other names. It isn&apos;t a better agent in general.</Paragraph>
            <Paragraph>One training, one seed: another training could score a little higher or lower. The original has its best prompt and may think before each turn. The trained model doesn&apos;t think.</Paragraph>
            <Paragraph>On {version.general_questions} general questions it went from {version.general_before} to {version.general_after}{chance && ", which could be chance"}.</Paragraph>
            <Paragraph>These {result.games} games only measure. They must never choose a setting: a next version would be tuned on other games.</Paragraph>
            <Paragraph>The games come from <OutLink href={benchmark.link}>{benchmark.name}</OutLink>, under the {benchmark.licence} licence. Recipe depth is its own label. {originOf(result)}</Paragraph>
          </Fold>}
        </>
      )}
    </Page>
  );
}

/** Makes a use case from these games, which then trains and scores like any other. */
function Teach({ result }: Own) {
  const { studio, choose, reload } = useStudio();
  const router = useRouter();
  const [amount, setAmount] = useState(String(result.amounts[1]));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const open = (id: string) => { choose(id); router.push("/data/"); };
  if (result.use_case) return <Section title="Train on these games"><Note>They already made a use case.</Note><Buttons><Button kind="main" onClick={() => open(result.use_case!)}>Open it</Button></Buttons></Section>;
  const make = async () => {
    setBusy(true);
    setError("");
    try {
      const { project } = await post<{ project: string }>(`/games/${result.id}/use-case`, { games: Number(amount) });
      await reload();
      open(project);
    } catch (problem) {
      setError(messageOf(problem));
      setBusy(false);
    }
  };
  return (
    <Section title="Train on these games">
      <Note>Each game is one example, and the model learns every call in it. You choose the model and approve the examples next.</Note>
      <Choices label="How many games" value={amount} onChange={setAmount} options={result.amounts.map((games) => ({ value: String(games), label: `${count(games)} games` }))} />
      {error && <Notice tone="error">{error}</Notice>}
      <Buttons><Button kind="main" disabled={busy || !studio} onClick={() => void make()}>{busy ? "Making the examples" : "Make the use case"}</Button></Buttons>
    </Section>
  );
}

function Data({ result }: Own) {
  const [depth, setDepth] = useState("");
  const [page, setPage] = useState(0);
  const [number, setNumber] = useState(LESSON);
  const base = `/games/${result.id}/training`;
  const { data, error } = useLoaded<Lessons>(`${base}?page=${page}${depth && `&depth=${depth}`}`);
  const lesson = useLoaded<SavedGame>(`${base}/${number}`);
  const [shown, setShown] = useState<SavedGame | null>(null);
  const [known, setKnown] = useState<Lessons | null>(null);
  if (lesson.data && lesson.data !== shown) setShown(lesson.data);
  if (data && data !== known) setKnown(data);
  const wrong = error || lesson.error;
  if (!known || !shown) return <Page title="Data">{wrong ? <Notice tone="error">{wrong}</Notice> : <Loading />}</Page>;
  const open = (next: number) => { setNumber(next); document.querySelector("#content")?.scrollIntoView({ block: "start" }); };
  return (
    <Page title="Data" notices={wrong && <Notice tone="error">{wrong}</Notice>}>
      <Answer title={`${count(result.training.games)} games to learn from`}>Made by code and won by a perfect player, so every call is right. Their items have other names than those of the {result.games} test games.</Answer>
      <Teach result={result} />
      <Replay key={shown.id} title={`Game ${count(number + 1)}`} game={shown} names={TEACHER} picks={null} />
      <Section title="All the games" aside={<Bar><Picker label="Recipe depth" value={depth} onChange={(next) => { setDepth(next); setPage(0); }} options={[{ value: "", label: "Every depth" }, ...known.depths.map((entry) => ({ value: String(entry), label: `Depth ${entry}` }))]} /><Button disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</Button><span className="num quiet">{page + 1} of {known.pages}</span><Button disabled={page + 1 >= known.pages} onClick={() => setPage(page + 1)}>Next</Button></Bar>}>
        <Table label="Games to learn from" pick top least={0} columns={[{ label: "Game" }, { label: "Recipe depth", width: 104, end: true }, { label: "Items", width: 64, end: true }, { label: "Turns", width: 64, end: true }]}>
          {known.games.map((entry) => (
            <Row key={entry.number} selected={entry.number === number}>
              <PickCell strong={entry.number === number} onPick={() => open(entry.number)}>Game {count(entry.number + 1)}</PickCell>
              <Cell end num>{entry.depth}</Cell><Cell end num>{entry.items}</Cell><Cell end num>{entry.turns}</Cell>
            </Row>
          ))}
        </Table>
      </Section>
    </Page>
  );
}

function Models({ result }: Own) {
  const desk = useVersion(result);
  const { version, scores, training } = result;
  const error = desk.error && <Notice tone="error">{desk.error}</Notice>;
  if (version.state !== "here" || !scores.trained) {
    return <Page title="Models" notices={error}><Answer title="The version behind this result isn't in your studio">{originOf(result)} It wins {scores.trained ? of(scores.trained) : "–"} games.</Answer><Offer main result={result} desk={desk} /></Page>;
  }
  const facts: [string, React.ReactNode][] = [
    ["Model", result.model_name], ["Origin", originOf(result)], ["Games won", `${of(scores.trained)}, 95% range ${percent(scores.trained.low)} to ${percent(scores.trained.high)}`],
    ["Learned from", `${count(training.games)} games won by a perfect player`], ["Step kept", `${count(version.kept_step)} of ${count(version.steps)}`], ["Added on", day(version.added_at!)],
    ["File", <Bar key="file"><span className="path">{version.path}</span><CopyButton text={version.path!} /></Bar>],
  ];
  const erase = (
    <Confirm title="Delete the file of version 1?" action="Delete" keep="Keep it" danger onConfirm={() => void desk.erase()} trigger={<Button disabled={desk.busy}>Delete the file</Button>}>
      This frees {size(version.file_bytes)}. Its scores and its games stay on the Benchmark page, and you can add it again while its original file is on this Mac.
    </Confirm>
  );
  return (
    <Page title="Models" notices={error} actions={erase}>
      <Answer title="Version 1 is on this Mac">One GGUF file of {size(version.file_bytes)}. It only knows this game, and it isn&apos;t a better agent in general.</Answer>
      <Section title="About it"><Facts items={facts} /></Section>
    </Page>
  );
}

const Training = ({ result }: Own) => (
  <Page title="Training"><Empty title="No training here yet" action={<ButtonLink kind="main" href="/data/">Train on its games</ButtonLink>}>Make a use case from the games first. The version you see here was {originOf(result).replace(/^T/, "t")}</Empty></Page>
);

const PAGES: Record<string, (own: Own) => React.ReactNode> = { "/": Home, "/data/": Data, "/benchmark/": Results, "/models/": Models };
/** A run, the settings and a new use case aren't pages of a game. Every other page is one of these. */
export function GamePages() {
  const here = usePathname();
  const { data, error } = useGame();
  if (!data) return <Page title="Crafting game">{error ? <Notice tone="error">{error}</Notice> : <Loading />}</Page>;
  const Open = PAGES[here.endsWith("/") ? here : `${here}/`] ?? Training;
  return <Open result={data} />;
}
