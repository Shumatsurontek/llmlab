"use client";

import { useRef } from "react";
import { Hills } from "@/components/hills";
import { Picker } from "@/components/kit";
import { useLook } from "@/components/painting";
import { heightOf } from "@/lib/by-type";
import { count, plural } from "@/lib/format";
import { useWidth } from "@/lib/use-width";

/** `all` is given when the count is a part of the type, as in 10 wrong answers of 20. */
export type Type = { name: string; count: number; all?: number };
const amountOf = (type: Type) => (type.all === undefined ? count(type.count) : `${count(type.count)} of ${count(type.all)}`);
const said = (type: Type, of: string) => (type.all === undefined ? plural(type.count, of) : `${amountOf(type)} ${of}`);
const PLAIN = ["label", "type"];
/** The same types as a list, for when their names have no room or a painting would show nothing. */
export const optionsOf = (types: Type[], named = "types") => [{ value: "", label: `All ${types.length} ${named}` }, ...types.map((type) => ({ value: type.name, label: `${type.name} (${amountOf(type)})` }))];
const LABEL_ROOM = 76;

/** The types once evened: none is taller than the second one. */
export function evened(types: Type[]): Type[] {
  const most = types.map((type) => type.count).sort((a, b) => b - a)[1] ?? 0;
  return types.map((type) => ({ ...type, count: Math.min(type.count, most) }));
}

/** One hill for each type, as tall as its count, or as its share when the count is a part. A click on a hill, or on its name, calls `onPick` with the type, or with "" to show them all.
 * `each` names what a hill stands for, `of` what is counted, and `note` says how it was counted. `height` says in words what makes a hill tall. The same `seed` paints the same picture. */
export function Landscape({ types, picked = "", onPick, each = "label", of = "example", note = "", height = "", seed = 0 }: { types: Type[]; picked?: string; onPick?: (name: string) => void; each?: string; of?: string; note?: string; height?: string; seed?: number }) {
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const look = useLook();
  const values = types.map(heightOf);
  const at = types.findIndex((type) => type.name === picked);
  const toggle = (name: string) => onPick?.(name === picked ? "" : name);
  const roomy = width === 0 || width / types.length >= LABEL_ROOM;
  const [least, most] = [Math.min(...values), Math.max(...values)];
  const unit = types[0]?.all === undefined ? "" : "%";
  const range = `${count(Math.round(least))}${unit} to ${count(Math.round(most))}${unit}`;
  const notes = [!PLAIN.includes(each) && `One ${look ? "hill" : "bar"} for each ${each}.`, height && (roomy || at >= 0 ? `Height: ${height}.` : `Height: ${height}, from ${range}.`), note].filter(Boolean).join(" ");
  return (
    <div ref={box} className="answers-view">
      <Hills values={values} names={types.map((type) => type.name)} seed={seed} at={at} onPick={(place) => toggle(types[place]!.name)} />
      <div className="labels" role="group" aria-label={`Show one ${each}`} data-roomy={roomy} style={{ "--of": types.length } as React.CSSProperties}>
        {types.map((type) => (
          <button key={type.name} type="button" disabled={!onPick} tabIndex={roomy ? undefined : -1} aria-pressed={type.name === picked} aria-label={`${type.name}, ${said(type, of)}`} data-tip={type.name} onClick={() => toggle(type.name)}>
            <i style={{ "--part": heightOf(type) / most } as React.CSSProperties} /><b>{type.name}</b><span className="num">{amountOf(type)}</span>
          </button>
        ))}
      </div>
      {(!roomy || notes) && (
        <div className="caption">
          {!roomy && onPick && <Picker label="Show" value={picked} onChange={onPick} options={optionsOf(types, each === "label" ? "labels" : "types")} />}
          <span className="num">{!roomy && (at >= 0 ? `${said(types[at]!, of)}. ` : height ? "" : `From ${range} ${of}s each. `)}{notes}</span>
        </div>
      )}
    </div>
  );
}
