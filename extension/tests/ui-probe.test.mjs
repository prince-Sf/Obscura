import assert from "node:assert/strict";
import { readFile, stat } from "node:fs/promises";
import test from "node:test";

test("checked-in UI probe artifact is a local ONNX model", async () => {
  const modelPath = new URL("../models/ui-grid-probe/onnx/ui_grid_probe.onnx", import.meta.url);
  const metadataPath = new URL("../models/ui-grid-probe/onnx/ui_grid_probe.metadata.json", import.meta.url);
  const [modelStats, metadataText] = await Promise.all([stat(modelPath), readFile(metadataPath, "utf8")]);
  const metadata = JSON.parse(metadataText);
  assert.ok(modelStats.size > 1000);
  assert.equal(metadata.format, "ONNX");
  assert.deepEqual(metadata.input.shape, [1, 64, 48]);
  assert.deepEqual(metadata.output.shape, [1, 64, 15]);
});

test("checked-in ScreenParse pilot is a local ONNX model", async () => {
  const modelPath = new URL("../models/screenparse-grid-probe/onnx/obscura_screenparse_grid_probe.onnx", import.meta.url);
  const metadataPath = new URL("../models/screenparse-grid-probe/onnx/obscura_screenparse_grid_probe.metadata.json", import.meta.url);
  const [modelStats, metadataText] = await Promise.all([stat(modelPath), readFile(metadataPath, "utf8")]);
  const metadata = JSON.parse(metadataText);
  assert.ok(modelStats.size > 1000);
  assert.equal(metadata.model, "obscura-screenparse-grid-probe");
  assert.equal(metadata.format, "ONNX");
  assert.deepEqual(metadata.input.shape, [1, 64, 48]);
  assert.deepEqual(metadata.output.shape, [1, 64, 15]);
});

test("checked-in multi-box sanity artifact exposes multiple slots per cell", async () => {
  const modelPath = new URL("../models/multibox-sanity/onnx/obscura_multibox_sanity.onnx", import.meta.url);
  const metadataPath = new URL("../models/multibox-sanity/onnx/obscura_multibox_sanity.metadata.json", import.meta.url);
  const [modelStats, metadataText] = await Promise.all([stat(modelPath), readFile(metadataPath, "utf8")]);
  const metadata = JSON.parse(metadataText);
  assert.ok(modelStats.size > 1000);
  assert.equal(metadata.model, "obscura-multibox-sanity");
  assert.equal(metadata.slotsPerCell, 3);
  assert.deepEqual(metadata.output.shape, [1, 64, 45]);
});

test("UI probe worker exposes derived results without network or screenshot serialization", async () => {
  const source = await readFile(new URL("../src/vision/ui-probe-worker.ts", import.meta.url), "utf8");
  assert.equal(/fetch\s*\(/.test(source), false);
  assert.equal(/https?:\/\//.test(source), false);
  assert.equal(/(localStorage|sessionStorage|indexedDB|sendBeacon|WebSocket|XMLHttpRequest)/.test(source), false);
  assert.equal(source.includes('type: "VISION_RESULT"'), true);
  assert.equal(source.includes("screenshotDataUrl: request.screenshotDataUrl"), false);
  assert.equal(source.includes("MODEL_CONFIGS[modelId].name"), true);
  assert.equal(source.includes("screenparse-grid-probe"), true);
  assert.equal(source.includes("multibox-sanity"), true);
  assert.equal(source.includes("slotsPerCell"), true);
});
