"use client";

import { Answer, Button } from "@/components/kit";
import { Page } from "@/components/page";

export default function Broken({ error, reset }: { error: Error; reset: () => void }) {
  return (
    <Page title="This page stopped" actions={<Button kind="main" onClick={reset}>Open it again</Button>}>
      <Answer title="Something in this page broke">Your runs are not affected: they continue in the studio&apos;s server. Message: {error.message}</Answer>
    </Page>
  );
}
