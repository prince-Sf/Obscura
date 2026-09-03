import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  compareDomAndVision,
  evaluateDetections,
  intersectionOverUnion,
  normalizeBenchmarkLabel,
} from "../dist/vision/benchmark.js";
import { VISION_MODEL_CATALOG } from "../dist/vision/model-catalog.js";

test("computes IoU and aggregate precision, recall, and F1", () => {
  assert.equal(
    intersectionOverUnion(
      { x: 0, y: 0, width: 10, height: 10 },
      { x: 5, y: 0, width: 10, height: 10 },
    ),
    1 / 3,
  );

  const metrics = evaluateDetections(
    [
      { id: "button-1", label: "button", bbox: { x: 10, y: 10, width: 100, height: 40 } },
      { id: "input-1", label: "input", bbox: { x: 10, y: 70, width: 200, height: 36 } },
    ],
    [
      { id: "visual-1", label: "button", bbox: { x: 12, y: 12, width: 96, height: 36 }, confidence: 0.9 },
      { id: "visual-2", label: "person", bbox: { x: 400, y: 400, width: 30, height: 30 }, confidence: 0.8 },
    ],
  );

  assert.equal(metrics.truePositive, 1);
  assert.equal(metrics.falsePositive, 1);
  assert.equal(metrics.falseNegative, 1);
  assert.equal(metrics.precision, 0.5);
  assert.equal(metrics.recall, 0.5);
  assert.equal(metrics.f1, 0.5);
  assert.equal(metrics.detectionCount, 2);
  assert.equal(metrics.matchedCount, 1);
  assert.equal(metrics.perClass.find((item) => item.label === "input")?.falseNegative, 1);
});

test("normalizes common UI aliases while retaining unknown model labels", () => {
  assert.equal(normalizeBenchmarkLabel("Text input"), "input");
  assert.equal(normalizeBenchmarkLabel("PASSWORD"), "password-field");
  assert.equal(normalizeBenchmarkLabel("  custom-widget  "), "custom-widget");
});

test("reports DOM/vision spatial agreement and disagreements", () => {
  const comparison = compareDomAndVision(
    [
      { id: "dom-button", bbox: { x: 0, y: 0, width: 100, height: 40 } },
      { id: "dom-input", bbox: { x: 0, y: 60, width: 200, height: 36 } },
    ],
    [
      { id: "visual-button", bbox: { x: 2, y: 2, width: 96, height: 36 } },
      { id: "visual-unmatched", bbox: { x: 500, y: 500, width: 20, height: 20 } },
    ],
  );

  assert.equal(comparison.domCount, 2);
  assert.equal(comparison.visualCount, 2);
  assert.equal(comparison.overlaps.length, 1);
  assert.deepEqual(comparison.domOnlyIds, ["dom-input"]);
  assert.deepEqual(comparison.visualOnlyIds, ["visual-unmatched"]);
});

test("catalog records the verified baseline and the bounded YOLOX candidate", () => {
  const baseline = VISION_MODEL_CATALOG.find((candidate) => candidate.availability === "baseline-installed");
  assert.equal(baseline?.id, "yolos-tiny-local-q4");
  assert.equal(baseline?.transformersJsCompatibility, "verified-local");
  assert.equal(baseline?.wasmCompatibility, "probe-timeout");
  const yolox = VISION_MODEL_CATALOG.find((candidate) => candidate.id === "yolox-nano-screenparse");
  assert.equal(yolox?.availability, "sanity-installed");
  assert.equal(yolox?.onnxCompatibility, "verified-local");
  assert.equal(yolox?.webGpuCompatibility, "verified-local");
  assert.equal(yolox?.wasmCompatibility, "verified-local");
  assert.ok(VISION_MODEL_CATALOG.some((candidate) => candidate.uiSuitability === "strong-ui-match"));
  assert.ok(VISION_MODEL_CATALOG.some((candidate) => candidate.availability === "native-only"));
});

test("benchmark output and runner contain no raw screenshot serialization or transport", async () => {
  const runner = await readFile(new URL("../../data/webpages/vision-benchmark.js", import.meta.url), "utf8");
  const source = await readFile(new URL("../src/vision/benchmark.ts", import.meta.url), "utf8");
  assert.equal(/fetch\s*\(\s*["']https?:\/\//.test(runner), false);
  assert.equal(/(localStorage|sessionStorage|indexedDB|sendBeacon|WebSocket|XMLHttpRequest)/.test(runner), false);
  assert.equal(runner.includes("screenshotDataUrl"), true);
  assert.equal(runner.includes("rawScreenshot"), false);
  assert.equal(source.includes("screenshot"), false);
});
