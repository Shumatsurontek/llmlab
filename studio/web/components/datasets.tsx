import { OutLink } from "@/components/kit";
import type { Licence } from "@/lib/types";

/** The name of the licence with a link to its text, or nothing when there is none. A copy can carry another licence than its original. */
export const LicenceLine = ({ licence }: { licence: Licence }) => (
  <>{licence.name && <OutLink href={licence.link}>{licence.name}</OutLink>}{licence.original && <>{licence.name && ", as written on this copy. "}Its original is under <OutLink href={licence.original_link}>{licence.original}</OutLink>.</>}</>
);
