import Link from "next/link";
import { Places } from "@/components/kit";

/** Three things to do with a version: talk to it, let it talk with others, and see what the training changed in its blocks. */
export function ModelPlaces({ open, version }: { open: "try" | "swarm" | "inside"; version?: number }) {
  const same = version ? `?version=${version}` : "";
  return <Places label="Models" value={open} options={[{ value: "try", label: "Try it", href: `/models/${same}` }, { value: "swarm", label: "Swarm", href: `/models/swarm/${same}` }, { value: "inside", label: "Inside the model", href: `/models/inside/${same}` }]} />;
}

/** Two ways to look inside: which blocks matter for the answers, and what goes through them. */
export const InsideViews = ({ open, version }: { open: "blocks" | "activations"; version: number }) => (
  <nav className="switch views" aria-label="Inside the model">
    <Link href={`/models/inside/?version=${version}`} aria-current={open === "blocks" ? "page" : undefined}>Blocks</Link>
    <Link href={`/models/inside/activations/?version=${version}`} aria-current={open === "activations" ? "page" : undefined}>Activations</Link>
  </nav>
);
