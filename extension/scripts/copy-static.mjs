import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const extensionRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const flavor = process.argv[2] ?? "chrome";
if (!new Set(["chrome", "firefox"]).has(flavor)) {
  throw new Error(`Unknown extension flavor: ${flavor}`);
}

const dist = resolve(extensionRoot, "dist");
await mkdir(dist, { recursive: true });
await mkdir(resolve(dist, "popup"), { recursive: true });
await cp(resolve(extensionRoot, "src/popup/popup.html"), resolve(dist, "popup/popup.html"));
await cp(resolve(extensionRoot, "src/popup/popup.css"), resolve(dist, "popup/popup.css"));
await cp(resolve(extensionRoot, "public/branding"), resolve(dist, "branding"), { recursive: true });
await cp(resolve(extensionRoot, "public/icons"), resolve(dist, "icons"), { recursive: true });
await cp(resolve(extensionRoot, "models"), resolve(dist, "models"), { recursive: true });
await cp(resolve(extensionRoot, "public/runtime"), resolve(dist, "runtime"), { recursive: true });

const manifest = await readFile(
  resolve(extensionRoot, `public/manifest.${flavor}.json`),
  "utf8",
);
await writeFile(resolve(dist, "manifest.json"), manifest);

console.log(`Built ${flavor} extension in ${dist}`);
