import { Cell, Row, Section, Table } from "@/components/kit";
import { count, percent } from "@/lib/format";
import type { Summary } from "@/lib/types";

const GROUPS = { topic: "By type", language: "By language" } as const;
const LANGUAGES: Record<string, string> = { en: "English", fr: "French" };

/** How the examples are spread, so that a missing type or language is seen before the training. */
export function Balance({ summary, names }: { summary: Pick<Summary, "topic" | "language">; names?: Record<string, string> }) {
  return (Object.keys(GROUPS) as (keyof typeof GROUPS)[]).map((group) => {
    const rows = Object.entries(summary[group]).sort((a, b) => b[1] - a[1]);
    const total = rows.reduce((sum, [, amount]) => sum + amount, 0);
    if (total === 0) return null;
    return (
      <Section key={group} title={GROUPS[group]}>
        <Table label={GROUPS[group]} least={0} columns={[{ label: group === "topic" ? "Type" : "Language" }, { label: "Examples", width: 112, end: true }, { label: "Share", width: 80, end: true }]}>
          {rows.map(([name, amount]) => <Row key={name}><Cell>{names?.[name] ?? LANGUAGES[name] ?? (name || "Not given")}</Cell><Cell end num>{count(amount)}</Cell><Cell end num>{percent(amount / total)}</Cell></Row>)}
        </Table>
      </Section>
    );
  });
}
