import type { Came, Asked, TalkAgent } from "./types";

type Palette = { colors: string[]; close_colors: [string, string][] };
type Worn = Pick<TalkAgent, "animal" | "color">;

const MOST = 4;
const areClose = (one: string, two: string, { close_colors }: Palette) => one === two || close_colors.some((pair) => pair.includes(one) && pair.includes(two));
const hasRoom = (worn: string[], palette: Palette): boolean => worn.length >= MOST || palette.colors.some((color) => !worn.some((other) => areClose(color, other, palette)) && hasRoom([...worn, color], palette));

/** The color of one who comes, by the same rule as the server, so that nothing changes when they start. Those who
 *  are here keep theirs, and two different animals can share one. */
export function colorFor(agent: Worn, here: Worn[], gone: Worn[], palette: Palette): string {
  const of = (those: Worn[]) => those.filter((one) => one.animal === agent.animal).map((one) => one.color);
  const [worn, before] = [of(here), of(gone)];
  const cost = (color: string) => [worn.includes(color), worn.filter((other) => areClose(color, other, palette)).length, before.filter((other) => areClose(color, other, palette)).length, color !== agent.color, !hasRoom([...worn, color], palette)].map(Number);
  const less = (one: number[], two: number[]) => { const at = one.findIndex((value, index) => value !== two[index]); return at >= 0 && one[at]! < two[at]!; };
  return [agent.color, ...palette.colors].reduce((best, color) => (less(cost(color), cost(best)) ? color : best));
}

/** The color of one who isn't in the group: always its own, or the one it wore when it was there. Another one is
 *  only given to those who come. */
export const colorAway = (agent: TalkAgent, were: TalkAgent[]): string => were.find((one) => one.id === agent.id)?.color ?? agent.color;

/** One of the four places. `next` takes it once the one who stands there has left. */
export type Spot = { agent: TalkAgent; soon: "" | "joins" | "leaves"; number: number | null; next: { agent: TalkAgent; number: number } | null };

/** What the meadow shows, and how many answers came. A carried animal lands when this changes: after the group is
 *  drawn with it, and also when the answer is no and the group stays the same. */
export const drawn = (spots: (Spot | null)[], answers: number): string => JSON.stringify([answers, spots.map((spot) => spot && [spot.agent.id, spot.soon, spot.next?.agent.id])]);

/** Whether this one waits beside the agent whose place it takes. */
export const isWaiting = (spot: Spot | null | undefined, agentId: string): boolean => spot?.next?.agent.id === agentId;

/** Who stands where: those who are here, and what is asked for the next turn. */
export function spotsOf(here: TalkAgent[], asked: Asked[]): (Spot | null)[] {
  const spots: (Spot | null)[] = Array.from({ length: MOST }, () => null);
  const settle = (spot: Spot) => {
    const at = spots[spot.agent.place ?? 0] ? spots.indexOf(null) : (spot.agent.place ?? 0);
    if (at >= 0) spots[at] = spot;
  };
  for (const agent of here) settle({ agent, soon: "", number: null, next: null });
  for (const { number, joins, leaves } of asked) {
    const leaving = leaves === null ? undefined : spots.find((spot) => spot?.agent.id === leaves);
    if (leaving) Object.assign(leaving, { soon: "leaves", number });
    if (!joins) continue;
    const taken = leaving ?? spots[joins.place ?? 0];
    if (taken?.soon === "leaves" && !taken.next) taken.next = { agent: joins, number };
    else settle({ agent: joins, soon: "joins", number, next: null });
  }
  return spots;
}

/** Who was there before the message of this place, whoever is there now. */
export function presentAt(agents: TalkAgent[], came: Came[], before: number): TalkAgent[] {
  return agents.filter((_, seat) => {
    const moves = came.filter((one) => one.seat === seat);
    const last = moves.filter((one) => one.before <= before).at(-1);
    return last ? last.joined : !moves[0]?.joined;
  });
}

/** The messages with the lines of those who joined and left between them. What came after the last message shows
 *  once that message is whole. */
export function threadOf<Said extends { place: number }>(messages: Said[], came: Came[], whole: boolean): ({ message: Said } | { came: Came })[] {
  const end = messages.length - (whole ? 0 : 1);
  const lines = came.filter((one) => one.before <= end);
  return [...messages.flatMap((message, at) => [...lines.filter((one) => one.before === at).map((one) => ({ came: one })), { message }]), ...lines.filter((one) => one.before >= messages.length).map((one) => ({ came: one }))];
}

/** Where a carried agent would land: the nearest place for one who is in the meadow, the nearest free one otherwise. */
export function landingAt(x: number, middles: number[], taken: boolean[], isIn: boolean): number {
  const near = middles.map((middle, at) => ({ at, away: Math.abs(middle - x) })).sort((one, two) => one.away - two.away);
  return (isIn ? near[0]! : (near.find(({ at }) => !taken[at]) ?? near[0]!)).at;
}
