import { OutLink } from "@/components/kit";
import type { Licence } from "@/lib/types";

/** The licence keeps its own name and a link to its text, beside our one sentence about it. A copy can carry another licence than its original. */
export const LicenceLine = ({ licence }: { licence: Licence }) => (
  <>{licence.line} {licence.name && <OutLink href={licence.link}>{licence.name}</OutLink>}{licence.original && <>{licence.name && ", as written on this copy"}. Its original is under <OutLink href={licence.original_link}>{licence.original}</OutLink>.</>}</>
);
