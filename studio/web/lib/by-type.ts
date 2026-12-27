/** A type is blue or green by its name alone, so it keeps its colour on every page, whatever its count or its place. */
export function isBlue(name: string): boolean {
  let mixed = 0x811c9dc5;
  for (let index = 0; index < name.length; index += 1) mixed = Math.imul(mixed ^ name.charCodeAt(index), 0x01000193);
  return ((mixed >>> 16) & 1) === 0;
}

const MOSTLY_ONE = 0.95;
/** How tall a type stands: its count, or the share of it in percent when the count is a part of the type. */
export const heightOf = ({ count, all }: { count: number; all?: number }) => (all === undefined ? count : all === 0 ? 0 : Math.round((1000 * count) / all) / 10);
/** The rule of the import, `one_kind`: with one type, or nearly all in one, a painting would show nothing. */
export const isOneKind = (counts: number[]) => counts.length < 2 || Math.max(...counts) > MOSTLY_ONE * counts.reduce((sum, count) => sum + count, 0) || counts.every((count) => count === 0);
