import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { postLast } from "../lib/api.ts";
import { SILENT, withoutExample } from "../lib/path.ts";

const source = (path) => readFile(new URL(`../${path}`, import.meta.url), "utf8");

test("a dataset that was not read is never told as one that can't be used", () => {
  const line = (dataset, why, columns = [], held = null) => ({ dataset, why, columns, line: held });
  const { toChoose, late, unread } = withoutExample([line("shown", "", [], {}), line("odd", "Its columns have to be chosen", ["left", "right"]), line("slow", SILENT), line("empty", "No answer to learn")]);
  assert.deepEqual([toChoose, late, unread].map((part) => part.map((entry) => entry.dataset)), [["odd"], ["slow"], ["empty"]]);
});

test("the server and the page name a silent Hugging Face with the same words", async () => {
  assert.ok((await source("../server/src/studio/bring/line.py")).includes(`"${SILENT}"`));
});

test("the stop of an import still leaves when its page closes", async () => {
  const sent = [];
  globalThis.fetch = async (path, asked) => { sent.push([path, asked]); return new Response("{}"); };
  postLast("/datasets/taking/stop", { ticket: "one" });
  assert.equal(sent[0][0], "/api/datasets/taking/stop");
  assert.equal(sent[0][1].keepalive, true);
  assert.deepEqual(JSON.parse(sent[0][1].body), { ticket: "one" });
  assert.match(await source("components/taking.tsx"), /addEventListener\("pagehide", leave\);\n +return \(\) => \{[^}]*leave\(\); \}/, "leaving by a link stops it too");
});

test("the list of imports opens the new page, and what is hidden leads back to it", async () => {
  const page = await source("app/traces/page.tsx");
  const list = page.slice(page.indexOf("function Imports("));
  assert.ok(list.includes("hrefOfOwn(entry.id)") && list.includes("hrefOfOwn(report.id)"));
  assert.ok(!list.includes("hrefOf("), "the four old tabs are not a way in any more");
  assert.match(page, /part === "private" \? <ButtonLink kind="main" href=\{hrefOfOwn\(report\.id\)\}>Back to the examples/);
});

test("the two columns follow the width of the page, which Saphira's panel makes smaller, and not the window", async () => {
  const style = await source("theme/bringing.css");
  assert.match(style, /container: bringing \/ inline-size/);
  const windows = style.split(/(?=@media|@container)/).filter((part) => part.startsWith("@media"));
  for (const part of windows) assert.ok(!/\.(two|pair) \{/.test(part.split("\n    }")[0]), part.slice(0, 80));
});
