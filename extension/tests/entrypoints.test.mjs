import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { test } from "node:test";

const extensionRoot = resolve(import.meta.dirname, "..");
const distRoot = resolve(extensionRoot, "dist");

const runtimeEntryPoints = [
  "background/service-worker.js",
  "popup/popup.js",
  "content/main.js",
];

test("built extension entrypoints exist and contain no unresolved local imports", async () => {
  for (const relativePath of runtimeEntryPoints) {
    const absolutePath = resolve(distRoot, relativePath);
    const source = await readFile(absolutePath, "utf8");

    assert.doesNotMatch(
      source,
      /(?:from\s*["']|import\(\s*["'])(?:\.{1,2}\/|\/)[^"']+["']/,
      `${relativePath} contains a local module import that is not bundled`,
    );
  }
});

test("manifest entrypoints resolve to generated files", async () => {
  const manifest = JSON.parse(await readFile(resolve(distRoot, "manifest.json"), "utf8"));
  const popupHtml = await readFile(resolve(distRoot, manifest.action.default_popup), "utf8");
  const popupScript = popupHtml.match(/<script\s+type="module"\s+src="([^"]+)"/i)?.[1];

  assert.equal(popupScript, "popup.js");

  for (const relativePath of [manifest.background.service_worker, manifest.content_scripts[0].js[0], `popup/${popupScript}`]) {
    await readFile(resolve(distRoot, relativePath), "utf8");
  }

  await readFile(resolve(distRoot, "perception/dom-perception.js"), "utf8");
  assert.ok(
    manifest.web_accessible_resources?.some((entry) =>
      entry.resources?.includes("perception/dom-perception.js")
    ),
    "the dynamically imported DOM perception module is not web-accessible",
  );
});
