import type { DatasetSelection, RowsKept, SelectedColumn, SelectedRow, WhyOut } from "./types";

const count = (rows: number) => rows.toLocaleString("en-US");
export const FEW_ROWS = 200;
export const spaced = (name: string) => name.replaceAll("_", " ");

/** Whether the person has something to choose. A small dataset with two columns has nothing: its page doesn't change. */
export const hasChoices = ({ columns, thoughts, limits, asks }: DatasetSelection) => columns.length > 0 || thoughts !== null || asks !== "" || new Set(limits.map((limit) => limit.examples)).size > 1;

/** The selection on the page as the server settled it, to ask for the same one with a single change. */
export const keptNow = ({ columns, tokens, thoughts }: DatasetSelection): RowsKept => ({
  tokens, thoughts: thoughts?.kept ?? false,
  keep: Object.fromEntries(columns.filter((column) => column.sure || column.values.some((value) => !value.kept)).map((column) => [column.name, column.values.filter((value) => value.kept).map((value) => value.name)])),
});

/** The page with what was just asked, while the server counts: a choice shows at once, and its counts follow. */
export const withAsked = (selection: DatasetSelection, asked: RowsKept | null): DatasetSelection => (asked === null ? selection : {
  ...selection, tokens: asked.tokens || selection.tokens, thoughts: selection.thoughts && { ...selection.thoughts, kept: asked.thoughts }, asks: asked.keep[selection.asks] ? "" : selection.asks,
  columns: selection.columns.map((column) => ({ ...column, values: column.values.map((value) => ({ ...value, kept: asked.keep[column.name]?.includes(value.name) ?? true })) })),
});

/** One value of a column ticked or not. A column whose values are all kept no longer sorts anything, unless it is the one that judges the rows. */
export function ticked(now: RowsKept, column: SelectedColumn, value: string, on: boolean): RowsKept {
  const kept = now.keep[column.name] ?? column.values.map((entry) => entry.name);
  const next = column.values.map((entry) => entry.name).filter((name) => (name === value ? on : kept.includes(name)));
  const { [column.name]: _, ...others } = now.keep;
  return { ...now, keep: next.length === column.values.length && !column.judges ? others : { ...others, [column.name]: next } };
}

/** One value of a column kept, and no other. */
export const alone = (now: RowsKept, column: SelectedColumn, value: string): RowsKept => ({ ...now, keep: { ...now.keep, [column.name]: [value] } });

const REASONS: [WhyOut, (rows: number, tokens: number) => string][] = [
  ["long", (rows, tokens) => `${count(rows)} ${rows === 1 ? "is" : "are"} longer than ${count(tokens)} tokens`],
  ["failed", (rows) => `${count(rows)} failed`],
  ["repeated", (rows) => `${count(rows)} ${rows === 1 ? "repeats" : "repeat"} another row`],
  ["yours", (rows) => `you left out ${count(rows)}`],
  ["unusable", (rows) => `${count(rows)} can't be used`],
];

/** Why rows are left out, each one counted once: the parts add up to what is missing. */
export function leftOut({ left_out: out, tokens }: Pick<DatasetSelection, "left_out" | "tokens">): string {
  const said = REASONS.flatMap(([kind, words]) => {
    const rows = out.filter((entry) => entry.kind === kind).reduce((sum, entry) => sum + entry.rows, 0);
    return rows > 0 ? [words(rows, tokens)] : [];
  });
  return said.length > 1 ? `${said.slice(0, -1).join(", ")} and ${said.at(-1)}` : (said[0] ?? "");
}

/** The line under the title already counts the rows that are too long. */
export const notTold = (notes: string[]) => notes.filter((note) => !note.endsWith("too long"));

export const WHY: Record<WhyOut, string> = { long: "too long", failed: "failed", repeated: "repeated", yours: "left out by you", unusable: "can't be used" };

/** One row of each value in turn, so that the first ones shown are not all of the same kind. */
export function mixed(rows: SelectedRow[], main: string): SelectedRow[] {
  const turns = new Map<string, number>();
  const turnOf = rows.map((row) => { const [name, turn] = [row.values[main] ?? "", turns.get(row.values[main] ?? "") ?? 0]; turns.set(name, turn + 1); return turn; });
  return rows.map((row, place) => ({ row, turn: turnOf[place]! })).sort((a, b) => a.turn - b.turn).map(({ row }) => row);
}

/** What is kept of one value and what it holds. A value that isn't ticked keeps none, whatever it would bring. */
export const hillsOf = (column: SelectedColumn) => column.values.map((value) => ({ ...value, now: value.kept ? value.examples : 0 }));
