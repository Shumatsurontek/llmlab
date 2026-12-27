import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = (path) => readFile(new URL(`../${path}`, import.meta.url), "utf8");

test("every page takes its top from one place, and an import keeps its own", async () => {
  const page = await source("components/page.tsx");
  assert.match(page, /back \? undefined : named \? "named" : tabs \? "tabs" : total !== undefined \? "total" : "alone"/);
  assert.match(page, /data-top=\{topOf\(\{ back, named, tabs, total \}\)\}/);
});

test("the name that a person gave stays on the screen, on the four pages that show it", async () => {
  const [start, traces] = [await source("app/start/page.tsx"), await source("app/traces/page.tsx")];
  assert.equal(start.match(/<Page named title=\{draft\.proposal!\.name\}/g).length, 3);
  assert.equal(traces.match(/<Page\n +named\n/g).length, 1);
});

test("a hidden name is still read aloud, and never where it is the only title", async () => {
  const style = await source("theme/top.css");
  assert.ok(!/display: none|visibility: hidden/.test(style));
  assert.match(style, /main:has\(> :is\(\.answer, \.empty\)\) > \.head\[data-top\]:not\(\[data-stuck="true"\], \[data-top="named"\], \[data-top="total"\]\) > h1/);
});

test("the tops come after the pages they change, and before the preview", async () => {
  const order = (await source("app/globals.css")).match(/theme\/[a-z]+\.css/g);
  assert.ok(order.indexOf("theme/side.css") < order.indexOf("theme/top.css") && order.indexOf("theme/top.css") < order.indexOf("theme/preview.css"));
});
