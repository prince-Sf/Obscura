import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, isAbsolute, join, normalize, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const repositoryRoot = resolve(fileURLToPath(new URL("..", import.meta.url)));
const pagesRoot = resolve(repositoryRoot, "data", "webpages");
const benchmarkRoot = resolve(repositoryRoot, "data", "benchmarks");
const extensionDistRoot = resolve(repositoryRoot, "extension", "dist");
const extensionAssetPrefix = "/extension/dist/";
const benchmarkAssetPrefix = "/benchmarks/";
const configuredPort = Number.parseInt(process.env.OBSCURA_TEST_PORT ?? "4173", 10);
const port = Number.isInteger(configuredPort) && configuredPort > 0 ? configuredPort : 4173;

const contentTypes = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
};

const server = createServer(async (request, response) => {
  const rawPath = (request.url ?? "/").split("?")[0];
  let requestedPath;
  try {
    requestedPath = decodeURIComponent(rawPath)
      .split(String.fromCharCode(92))
      .join("/");
  } catch {
    response.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
    response.end("Invalid path");
    return;
  }

  // Reject traversal before path normalization. This also covers encoded
  // `..` segments and Windows-style separators.
  if (requestedPath.split("/").some((segment) => segment === "..")) {
    response.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
    response.end("Invalid path");
    return;
  }

  const servingExtensionAsset = requestedPath.startsWith(extensionAssetPrefix);
  const servingBenchmarkAsset = requestedPath.startsWith(benchmarkAssetPrefix);
  const assetRoot = servingExtensionAsset
    ? extensionDistRoot
    : servingBenchmarkAsset
      ? benchmarkRoot
      : pagesRoot;
  const relativePath = servingExtensionAsset
    ? `/${requestedPath.slice(extensionAssetPrefix.length)}`
    : servingBenchmarkAsset
      ? `/${requestedPath.slice(benchmarkAssetPrefix.length)}`
      : requestedPath === "/"
        ? "/login.html"
        : requestedPath;
  const candidate = resolve(normalize(join(assetRoot, `.${relativePath}`)));
  const pathFromRoot = relative(assetRoot, candidate);

  if (pathFromRoot.startsWith("..") || isAbsolute(pathFromRoot)) {
    response.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
    response.end("Invalid path");
    return;
  }

  try {
    const fileInfo = await stat(candidate);
    if (!fileInfo.isFile()) throw new Error("Not a file");
    response.writeHead(200, {
      "Content-Type": contentTypes[extname(candidate)] ?? "application/octet-stream",
      "Cache-Control": "no-store",
    });
    createReadStream(candidate).pipe(response);
  } catch {
    response.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    response.end("Not found");
  }
});

server.listen(port, "127.0.0.1", () => {
  console.log(`Serving synthetic Obscura pages at http://127.0.0.1:${port}/`);
});
