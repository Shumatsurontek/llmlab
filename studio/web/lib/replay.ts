/** One saved game in, what each turn means out. The words come from the saved call and the game's reply, by fixed rules. */
type Parts = [string, number][];
/** `make` and `use` are what a perfect player makes and uses of this item. `tree` is false for a starting item that the recipe doesn't need. */
export type Item = { code: string; tree: boolean; start: number; make: number; use: number; recipe: { gives: number; parts: Parts } | null };
/** What the model wrote, what the game replied, and whether it refused. */
export type Played = { won: boolean; end: string; turns: [string, string, boolean][] };
export type SideName = "original" | "trained";
export type SavedGame = { id: string; depth: number; goal: number; items: Item[] } & Record<SideName, Played | null>;
export type Kind = "start" | "asks" | "makes" | "refused" | "won";
export type Frame = { kind: Kind; call: string; reply: string; held: Map<string, number>; made: Map<string, number>; asked: Set<string>; touched: string[]; unasked: string | null };

const ALPHABET = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"];
const PASSES = 8;
export const letterOf = (place: number): string => (place === 0 ? "Goal" : place <= ALPHABET.length ? ALPHABET[place - 1]! : `${ALPHABET[(place - 1) % ALPHABET.length]}${Math.floor((place - 1) / ALPHABET.length) + 1}`);
export const listed = (words: string[]): string => (words.length < 2 ? words.join("") : `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`);

type Name = (code: string) => string;
const REFUSALS: [RegExp, (name: Name, found: string[], item: string) => string][] = [
  [/^Error: count (-?\d+) is not a multiple of the recipe's result, (\d+)$/, (_, found, item) => `Refused: ${item} comes ${found[2]} at a time, not ${found[1]}.`],
  [/^Error: missing required ingredient (\S+)$/, (name, found, item) => `Refused: ${item} also needs ${name(found[1]!)}.`],
  [/^Error: wrong amount of (\S+)\. Need (\d+), provided (-?\d+)$/, (name, found) => `Refused: it takes ${found[2]} ${name(found[1]!)}, not ${found[3]}.`],
  [/^Error: extra ingredients not required: (.+)$/, (name, found, item) => `Refused: ${item} needs no ${found[1]!.split(", ").map(name).join(" or ")}.`],
  [/^Error: not enough in the inventory: (.+)$/, (name, found) => `Refused: it holds ${listed([...found[1]!.matchAll(/(\S+): need (\d+), have (\d+)/g)].map(([, code, need, have]) => `${have} ${name(code!)} and needs ${need}`))}.`],
  [/^Error: no recipe found for (\S+)$/, (name, found) => `Refused: ${name(found[1]!)} can't be made.`],
];

/** An unknown reply is shown as it is. */
function refusalOf(reply: string, name: Name, item: string): string {
  for (const [shape, say] of REFUSALS) {
    const found = reply.match(shape);
    if (found) return say(name, found, item);
  }
  return reply;
}

type Call = { tool: string; arguments: { items?: string[]; item?: string; count?: number; ingredients?: Record<string, number> } };
function callIn(text: string): Call | null {
  try {
    const call = JSON.parse(text) as Call | null;
    return call?.arguments ? call : null;
  } catch {
    return null;
  }
}

export function replay(game: SavedGame, played: Played): Frame[] {
  const place = new Map(game.items.map((item, at) => [item.code, at]));
  const name: Name = (code) => (place.has(code) ? letterOf(place.get(code)!) : `“${code}”`);
  const parts = (pairs: Parts) => pairs.map(([code, amount]) => `${amount} ${name(code)}`).join(" + ");
  const held = new Map(game.items.map((item) => [item.code, item.start]));
  const made = new Map<string, number>();
  const asked = new Set<string>();
  const frame = (kind: Kind, call: string, reply: string, touched: string[] = [], unasked: string | null = null): Frame => ({ kind, call, reply, held: new Map(held), made: new Map(made), asked: new Set(asked), touched, unasked });
  const turnOf = ([text, reply, refused]: [string, string, boolean]): Frame => {
    const call = callIn(text);
    if (!call) return frame("refused", "Writes something the game can't read.", "Refused: not a tool call.");
    const { items = [], item = "", count = 0, ingredients = {} } = call.arguments;
    if (call.tool === "get_info" && !refused) {
      for (const code of items) asked.add(code);
      const told = items.map((code) => {
        const recipe = game.items[place.get(code) ?? -1]?.recipe;
        if (recipe) return `${parts(recipe.parts)} make ${recipe.gives} ${name(code)}.`;
        const elsewhere = reply.split("\n").some((line) => line.startsWith(`${code}: `) && line.includes(" Recipe: "));
        return elsewhere ? `${name(code)} can be made, but isn't needed here.` : `${name(code)} can't be made.`;
      });
      return frame("asks", `Asks how to make ${listed(items.map((code) => (place.get(code) === 0 ? "the goal" : name(code))))}.`, told.join(" "), items);
    }
    if (call.tool === "craft") {
      const unasked = asked.has(item) ? null : item;
      if (!refused) {
        for (const [code, amount] of Object.entries(ingredients)) held.set(code, (held.get(code) ?? 0) - amount);
        held.set(item, (held.get(item) ?? 0) + count);
        made.set(item, (made.get(item) ?? 0) + count);
      }
      return frame(refused ? "refused" : "makes", `${refused ? "Tries to make" : "Makes"} ${count} ${name(item)} from ${parts(Object.entries(ingredients)) || "nothing"}.`, refused ? refusalOf(reply, name, name(item)) : "Done.", [item], unasked);
    }
    if (call.tool === "finish" && !refused) return frame(played.won ? "won" : "refused", "Says it has finished.", played.won ? "Right: the goal is made." : "Lost: the goal isn't made.");
    if (refused) return frame("refused", "Writes something the game can't read.", reply);
    return frame("asks", "Looks at what it holds.", "The game lists it.");
  };
  return [frame("start", "", ""), ...played.turns.map(turnOf)];
}

const STOPPED: Record<string, string> = { loop: "Stopped: it repeats itself", turns: "Stopped: out of turns", format: "Stopped: not a tool call" };
export const endOf = (played: Played): string => (played.won ? "Won" : played.end === "finished" ? "Lost" : (STOPPED[played.end] ?? "Stopped"));

/** What is still to make at this turn, to the amounts of a perfect player. */
export const missingIn = (game: SavedGame, frame: Frame): [string, number][] =>
  game.items.filter((item) => item.make > 0).map((item, at): [string, number] => [item.code, (at === 0 ? game.goal : item.use) - (frame.made.get(item.code) ?? 0)]).filter(([, amount]) => amount > 0);

/** The items it tried to make without having asked how, up to this turn. */
export const guessedBy = (frames: Frame[], now: number): string[] =>
  [...new Set(frames.slice(0, now + 1).flatMap((frame) => (frame.unasked && !frames[now]!.asked.has(frame.unasked) ? [frame.unasked] : [])))];

export type Dot = { code: string; item: Item | null };
/** Made items sit by their distance from the goal, the starting items on the last line. A way that skips a line bends there. */
export function layers(game: SavedGame): { lines: Dot[][]; ways: string[][] } {
  const tree = game.items.filter((item) => item.tree);
  const known = new Map(tree.map((item) => [item.code, item]));
  const level = new Map<string, number>();
  const walk = (code: string, depth: number) => {
    if ((level.get(code) ?? -1) >= depth) return;
    level.set(code, depth);
    for (const [part] of known.get(code)!.recipe?.parts ?? []) walk(part, depth + 1);
  };
  walk(tree[0]!.code, 0);
  const last = Math.max(...tree.filter((item) => item.recipe).map((item) => level.get(item.code)!)) + 1;
  for (const item of tree) if (!item.recipe) level.set(item.code, last);
  const lines: Dot[][] = Array.from({ length: last + 1 }, (_, depth) => tree.filter((item) => level.get(item.code) === depth).map((item) => ({ code: item.code, item })));
  const ways = tree.flatMap((item) => (item.recipe?.parts ?? []).map(([part]) => {
    const from = level.get(item.code)!;
    const bends = Array.from({ length: level.get(part)! - from - 1 }, (_, at) => `${item.code}>${part}>${at}`);
    bends.forEach((code, at) => lines[from + 1 + at]!.push({ code, item: null }));
    return [item.code, ...bends, part];
  }));
  const steps = ways.flatMap((way) => way.slice(1).map((to, at) => [way[at]!, to] as const));
  const sort = (depth: number, near: number) => {
    const spot = new Map(lines[near]!.map((dot, at) => [dot.code, (at + 0.5) / lines[near]!.length]));
    const middle = (code: string) => {
      const beside = steps.filter((step) => step.includes(code)).map(([from, to]) => spot.get(from === code ? to : from)).filter((at) => at !== undefined);
      return beside.length ? beside.reduce((sum, at) => sum + at, 0) / beside.length : 0.5;
    };
    lines[depth] = lines[depth]!.map((dot) => [middle(dot.code), dot] as const).sort((one, other) => one[0] - other[0]).map(([, dot]) => dot);
  };
  for (let pass = 0; pass < PASSES; pass++) {
    for (let depth = 1; depth <= last; depth++) sort(depth, depth - 1);
    if (pass < PASSES - 1) for (let depth = last - 1; depth > 0; depth--) sort(depth, depth + 1);
  }
  return { lines, ways };
}
