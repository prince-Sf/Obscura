import { build } from "esbuild";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const extensionRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

const commonOptions = {
  bundle: true,
  format: "esm",
  platform: "browser",
  target: "es2022",
  sourcemap: false,
  legalComments: "none",
};

await Promise.all([
  build({
    ...commonOptions,
    absWorkingDir: extensionRoot,
    entryPoints: [resolve(extensionRoot, "src/background/service-worker.ts")],
    outfile: resolve(extensionRoot, "dist/background/service-worker.js"),
  }),
  build({
    ...commonOptions,
    absWorkingDir: extensionRoot,
    entryPoints: [resolve(extensionRoot, "src/popup/popup.ts")],
    outfile: resolve(extensionRoot, "dist/popup/popup.js"),
  }),
]);

console.log("Bundled extension popup and service-worker entrypoints.");
