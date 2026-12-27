"use client";

import { Bar, Picker } from "@/components/kit";
import { Landscape, optionsOf, type Type } from "@/components/landscape";
import { heightOf, isOneKind } from "@/lib/by-type";

/** The types of a table, as the landscape of the import. One click shows a type, and a second one shows them all.
 * When a painting would show nothing, the types stay in a list, and a single type has nothing to choose. */
export function ByType({ types, of, height, seed, picked, onPick }: { types: Type[]; of: string; height: string; seed: number; picked: string; onPick: (name: string) => void }) {
  if (types.length < 2) return null;
  if (!isOneKind(types.map(heightOf))) return <div className="bringing by-type"><Landscape types={types} each="type" of={of} height={height} seed={seed} picked={picked} onPick={onPick} /></div>;
  return <Bar><Picker label="Type" value={picked} onChange={onPick} options={optionsOf(types)} /></Bar>;
}
