import { ButtonLink, Empty } from "@/components/kit";
import { Page } from "@/components/page";

/** A training needs at least one example, and this use case has none left. */
export const NothingToLearn = () => (
  <Page title="Training">
    <Empty title="No example to learn from" action={<ButtonLink kind="main" href="/data/">Open Data</ButtonLink>}>None is approved or waiting for you.</Empty>
  </Page>
);
