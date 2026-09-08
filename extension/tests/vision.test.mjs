import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { captureVisibleTab } from "../dist/capture/screenshot-adapter.js";
import { imageBoxToViewport } from "../dist/vision/coordinates.js";
import { detectInferenceBackend, chooseInferenceBackend } from "../dist/vision/backend-selection.js";
import { createPerceptionResult, mergeVisualPerception } from "../dist/vision/fusion.js";

test("validates privileged screenshot results without sending them elsewhere", async () => {
  const dataUrl = "data:image/png;base64,AAAA";
  const extensionApi = {
    tabs: {
      captureVisibleTab: async (windowId, options) => {
        assert.equal(windowId, 7);
        assert.equal(options.format, "png");
        return dataUrl;
      },
    },
  };
  assert.equal(await captureVisibleTab(extensionApi, 7), dataUrl);

  await assert.rejects(
    () => captureVisibleTab({ tabs: { captureVisibleTab: async () => "not-an-image" } }, 7),
    /invalid screenshot/i,
  );
});

test("converts screenshot pixel boxes to viewport CSS-pixel boxes and clamps them", () => {
  assert.deepEqual(
    imageBoxToViewport(
      { xmin: 100, ymin: 50, xmax: 700, ymax: 350 },
      { width: 800, height: 400 },
      { width: 400, height: 200 },
    ),
    { x: 50, y: 25, width: 300, height: 150 },
  );
  assert.deepEqual(
    imageBoxToViewport(
      { xmin: -20, ymin: -10, xmax: 900, ymax: 500 },
      { width: 800, height: 400 },
      { width: 400, height: 200 },
    ),
    { x: 0, y: 0, width: 400, height: 200 },
  );
});

test("selects WebGPU only when a usable adapter is available", async () => {
  assert.equal(chooseInferenceBackend(true), "webgpu");
  assert.equal(chooseInferenceBackend(false), "wasm");
  assert.equal(
    await detectInferenceBackend({ navigator: { gpu: { requestAdapter: async () => ({}) } } }),
    "webgpu",
  );
  assert.equal(
    await detectInferenceBackend({ navigator: { gpu: { requestAdapter: async () => null } } }),
    "wasm",
  );
  assert.equal(
    await detectInferenceBackend({ navigator: { gpu: { requestAdapter: async () => { throw new Error("unsupported"); } } } }),
    "wasm",
  );
});

const domDetection = {
  elementId: "obscura-element-001",
  type: "password",
  bbox: { x: 10, y: 20, width: 200, height: 32 },
  confidence: 1,
  source: "dom",
};

const visualDetection = {
  id: "visual-001",
  type: "person",
  label: "person",
  confidence: 0.94,
  bbox: { x: 240, y: 80, width: 120, height: 180 },
  source: "vision",
  model: "Xenova/yolos-tiny",
  modelVersion: "q4-onnx-local",
  backend: "wasm",
};

function baseContext() {
  return {
    schemaVersion: "1.1",
    timestamp: "2026-09-01T00:00:00.000Z",
    viewport: { width: 800, height: 600, devicePixelRatio: 1 },
    page: { origin: "http://127.0.0.1:4173" },
    elements: [],
    detections: [domDetection],
    visualDetections: [],
    privacy: {
      captureScope: "visible-viewport-dom",
      rawInputValuesIncluded: false,
      rawScreenshotIncluded: false,
      rawScreenshotPersisted: false,
      externalTransmissionAllowed: false,
      visualContextTransmissionAllowed: false,
    },
  };
}

test("keeps DOM and visual sources separate while integrating visual metadata", () => {
  const perception = createPerceptionResult([domDetection], [visualDetection]);
  assert.deepEqual(perception.domDetections, [domDetection]);
  assert.deepEqual(perception.visualDetections, [visualDetection]);

  const merged = mergeVisualPerception(baseContext(), [visualDetection], {
    status: "complete",
    model: "Xenova/yolos-tiny",
    modelVersion: "q4-onnx-local",
    backend: "wasm",
    metrics: {
      screenshotCaptureMs: 4,
      imageDecodeMs: 3,
      preprocessingMs: 5,
      modelInitializationMs: 90,
      inferenceMs: 120,
      postprocessingMs: 2,
      totalMs: 224,
      imageWidth: 1600,
      imageHeight: 1200,
      modelSizeBytes: 7809003,
      modelReused: false,
    },
  });
  assert.equal(merged.visualDetections[0].source, "vision");
  assert.equal(merged.detections[0].source, "dom");
  assert.equal(merged.privacy.captureScope, "visible-viewport-dom-and-screen");
  assert.equal(merged.privacy.rawScreenshotIncluded, false);
  assert.equal(merged.privacy.rawScreenshotPersisted, false);
  assert.equal(merged.privacy.visualContextTransmissionAllowed, false);
  assert.equal("screenshotDataUrl" in merged, false);
  assert.equal(JSON.stringify(merged).includes("base64"), false);
});

test("bundled worker is self-contained and configured for local-only model resources", async () => {
  const source = await readFile(new URL("../src/vision/inference-worker.ts", import.meta.url), "utf8");
  const bundle = await readFile(new URL("../dist/vision/inference-worker.js", import.meta.url), "utf8");
  assert.match(source, /allowRemoteModels\s*=\s*false/);
  assert.match(source, /local_files_only:\s*true/);
  assert.match(source, /useWasmCache\s*=\s*false/);
  assert.match(source, /location\.origin/);
  assert.equal(/from\s+["']onnxruntime-web\/webgpu["']/.test(bundle), false);
  assert.equal(bundle.includes("screenshotDataUrl"), true);
  assert.equal(bundle.includes("rawScreenshotIncluded"), false);
});

test("the built content script is a classic manifest-compatible bundle", async () => {
  const bundle = await readFile(new URL("../dist/content/main.js", import.meta.url), "utf8");
  assert.equal(bundle.includes("export {}"), false);
  assert.equal(bundle.includes("(() =>"), true);
  assert.equal(bundle.includes("extensionApi.runtime.getURL"), true);
});

test("the checked-in YOLOX-Nano sanity artifact has the recorded local contract", async () => {
  const model = await readFile(new URL("../models/yolox-nano-screenparse/onnx/obscura_yolox_nano_screenparse.onnx", import.meta.url));
  const metadataText = await readFile(new URL("../models/yolox-nano-screenparse/onnx/obscura_yolox_nano_screenparse.metadata.json", import.meta.url), "utf8");
  const metadata = JSON.parse(metadataText);
  assert.equal(model.byteLength, 3_759_992);
  assert.equal(createHash("sha256").update(model).digest("hex"), "9817fc15b72f0f4093af505ece05751e7da67db674d74c7a4df97a41fe0cb2b6");
  assert.deepEqual(metadata.input.shape, [1, 3, 416, 416]);
  assert.deepEqual(metadata.output.shape, [1, 3549, 15]);
  assert.equal(metadata.parameterCount, 898509);
  assert.equal(metadata.validation.onnxChecker, "passed");
  assert.equal(metadata.validation.onnxRuntimeCpu, "passed");
});

test("the checked-in q4 model asset has the recorded size and digest", async () => {
  const model = await readFile(new URL("../models/Xenova/yolos-tiny/onnx/model_q4.onnx", import.meta.url));
  assert.equal(model.byteLength, 7_809_003);
  assert.equal(
    createHash("sha256").update(model).digest("hex"),
    "a3e0b7d8931274aee8af01dc31b35d9c379247bdb7c86eaf222090728c4a894b",
  );
});

test("the matching local JSEP runtime assets are packaged for WebGPU and WASM", async () => {
  const jsepModule = await readFile(
    new URL("../dist/runtime/ort-wasm-simd-threaded.jsep.mjs", import.meta.url),
  );
  const jsepWasm = await readFile(
    new URL("../dist/runtime/ort-wasm-simd-threaded.jsep.wasm", import.meta.url),
  );
  assert.ok(jsepModule.byteLength > 40_000);
  assert.ok(jsepWasm.byteLength > 20_000_000);
});

test("capture and vision modules contain no backend transport path", async () => {
  const captureSource = await readFile(new URL("../src/capture/screenshot-adapter.ts", import.meta.url), "utf8");
  const workerSource = await readFile(new URL("../src/vision/inference-worker.ts", import.meta.url), "utf8");
  assert.equal(/\b(fetch|XMLHttpRequest|sendBeacon|WebSocket)\b/.test(captureSource), false);
  assert.equal(workerSource.includes("backend"), true);
  assert.equal(workerSource.includes("screenshotDataUrl"), true);
  assert.equal(workerSource.includes("postMessage({\n    type: \"VISION_RESULT\""), true);
  assert.equal(workerSource.includes("dataUrl"), true);
});
