import { build } from "esbuild";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const extensionRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

await build({
  absWorkingDir: extensionRoot,
  entryPoints: [resolve(extensionRoot, "src/content/main.ts")],
  bundle: true,
  format: "iife",
  platform: "browser",
  target: "es2022",
  outfile: resolve(extensionRoot, "dist/content/main.js"),
  sourcemap: false,
  legalComments: "none",
});

console.log("Bundled classic Obscura content script.");
