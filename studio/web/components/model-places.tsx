import { Places } from "@/components/kit";

/** Two views of the same version: talking to it, and what the training changed in its blocks. */
export const ModelPlaces = ({ open, version }: { open: "try" | "inside"; version: number }) => (
  <Places label="Models" value={open} options={[{ value: "try", label: "Try it", href: `/models/?version=${version}` }, { value: "inside", label: "Inside the model", href: `/models/inside/?version=${version}` }]} />
);
