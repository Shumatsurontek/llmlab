import type { ColumnsChosen } from "./types";

/** A file whose columns the person has to choose, with those still to read after it. `into` is the import they go to. */
export type UnsureFile = { file: File; rest: File[]; into?: string; wholeOnly: boolean };

let held: UnsureFile | null = null;
export const heldFile = () => held;

/** An address can't hold a file, so it stays in the page. A reload loses it, and the next page asks for it again. */
export function holdFile(file: UnsureFile): string {
  held = file;
  return `/dataset/?${new URLSearchParams({ columns: file.file.name })}`;
}

export const askedOf = (name: string, wholeOnly: boolean, chosen: ColumnsChosen | null) => ({ name, whole_lines_only: String(wholeOnly), ...(chosen && { chosen: JSON.stringify(chosen) }) });
