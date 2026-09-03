import { build } from "esbuild";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const extensionRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

await build({
  absWorkingDir: extensionRoot,
  entryPoints: [resolve(extensionRoot, "src/vision/inference-worker.ts")],
  bundle: true,
  format: "esm",
  platform: "browser",
  target: "es2022",
  outfile: resolve(extensionRoot, "dist/vision/inference-worker.js"),
  sourcemap: false,
  legalComments: "none",
  plugins: [
    {
      name: "local-onnxruntime-webgpu",
      setup(buildContext) {
        buildContext.onResolve(
          { filter: /^onnxruntime-web\/webgpu$/ },
          () => ({
            path: resolve(extensionRoot, "node_modules/onnxruntime-web/dist/ort.all.js"),
          }),
        );
      },
    },
  ],
});

console.log("Bundled local vision inference worker.");
