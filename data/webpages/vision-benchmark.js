import { compareDomAndVision, evaluateDetections } from "/extension/dist/vision/benchmark.js";

const viewport = { width: 1280, height: 900, devicePixelRatio: 1 };
const runButton = document.querySelector("#run");
const modelSelect = document.querySelector("#model");
const backendSelect = document.querySelector("#backend");
const statusElement = document.querySelector("#status");
const summaryElement = document.querySelector("#summary");
const resultsElement = document.querySelector("#results");

function setStatus(message, state = "running") {
  statusElement.textContent = message;
  statusElement.dataset.state = state;
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatMs(value) {
  return `${Math.round(value)} ms`;
}

function formatBytes(value) {
  if (!Number.isFinite(value) || value <= 0) return "—";
  if (value >= 1024 * 1024) return `${(value / (1024 * 1024)).toFixed(2)} MB`;
  return `${Math.round(value / 1024)} KB`;
}

function createCell(value, className = "") {
  const cell = document.createElement("td");
  cell.textContent = String(value);
  if (className) cell.className = className;
  return cell;
}

function renderSummary(results) {
  const totalDetections = results.reduce((total, result) => total + result.metrics.detectionCount, 0);
  const totalGroundTruth = results.reduce((total, result) => total + result.metrics.truePositive + result.metrics.falseNegative, 0);
  const averageTotalMs = results.length
    ? results.reduce((total, result) => total + result.totalMs, 0) / results.length
    : 0;
  const averageInferenceMs = results.length
    ? results.reduce((total, result) => total + result.visualPerception.metrics.inferenceMs, 0) / results.length
    : 0;
  const backend = results[0]?.visualPerception.backend?.toUpperCase() ?? "—";
  const model = results[0]?.visualPerception.model ?? "—";
  const modelSize = results[0]?.visualPerception.metrics.modelSizeBytes ?? 0;
  summaryElement.replaceChildren();
  for (const [label, value] of [
    ["Model", model],
    ["Model size", formatBytes(modelSize)],
    ["Pages", results.length],
    ["Backend", backend],
    ["Detections", `${totalDetections} / ${totalGroundTruth} GT`],
    ["Average inference", formatMs(averageInferenceMs)],
    ["Average total", formatMs(averageTotalMs)],
  ]) {
    const article = document.createElement("article");
    article.className = "metric";
    const labelElement = document.createElement("small");
    labelElement.textContent = label;
    const valueElement = document.createElement("strong");
    valueElement.textContent = String(value);
    article.append(labelElement, valueElement);
    summaryElement.append(article);
  }
}

function renderResults(results) {
  resultsElement.replaceChildren();
  for (const result of results) {
    const row = document.createElement("tr");
    const overlap = `${result.comparison.overlaps.length} / ${result.comparison.domCount}`;
    row.append(
      createCell(result.pageId),
      createCell(result.visualPerception.model),
      createCell(result.visualPerception.backend.toUpperCase()),
      createCell(formatBytes(result.visualPerception.metrics.modelSizeBytes)),
      createCell(result.metrics.detectionCount),
      createCell(formatPercent(result.metrics.precision)),
      createCell(formatPercent(result.metrics.recall)),
      createCell(formatPercent(result.metrics.f1)),
      createCell(result.metrics.matchedCount ? result.metrics.meanIoU.toFixed(3) : "—"),
      createCell(formatPercent(result.metrics.averageConfidence)),
      createCell(formatMs(result.visualPerception.metrics.screenshotCaptureMs)),
      createCell(formatMs(result.visualPerception.metrics.modelInitializationMs)),
      createCell(formatMs(result.visualPerception.metrics.preprocessingMs)),
      createCell(formatMs(result.visualPerception.metrics.inferenceMs)),
      createCell(formatMs(result.visualPerception.metrics.postprocessingMs)),
      createCell(formatMs(result.totalMs)),
      createCell(overlap),
    );
    resultsElement.append(row);
  }
}

function waitForFrameLoad(frame) {
  return new Promise((resolve, reject) => {
    frame.addEventListener("load", () => resolve(), { once: true });
    frame.addEventListener("error", () => reject(new Error("A benchmark fixture could not be loaded.")), { once: true });
  });
}

async function resolveFixture(frame, page) {
  frame.src = page.path;
  await waitForFrameLoad(frame);
  const fixtureDocument = frame.contentDocument;
  if (!fixtureDocument) throw new Error(`Could not inspect ${page.id}.`);
  const frameElements = [...fixtureDocument.querySelectorAll("[data-benchmark-id]")];
  const frameRect = frame.getBoundingClientRect();
  const boxFor = (element) => {
    const rect = element.getBoundingClientRect();
    return {
      x: rect.left - frameRect.left,
      y: rect.top - frameRect.top,
      width: rect.width,
      height: rect.height,
    };
  };
  const byId = new Map(frameElements.map((element) => [element.dataset.benchmarkId, element]));
  const groundTruth = page.objects.map((object) => {
    const element = byId.get(object.id) ?? fixtureDocument.querySelector(object.selector);
    if (!element) throw new Error(`Ground truth selector missing: ${page.id}/${object.id}`);
    return { id: object.id, label: object.label, bbox: boxFor(element) };
  });
  const domElements = frameElements.map((element) => ({
    id: element.dataset.benchmarkId,
    bbox: boxFor(element),
  }));
  return { groundTruth, domElements };
}

async function imageToDataUrl(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Screenshot unavailable: ${url}`);
  const blob = await response.blob();
  return await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => resolve(reader.result));
    reader.addEventListener("error", () => reject(new Error("Could not read a local benchmark image.")));
    reader.readAsDataURL(blob);
  });
}

function createWorkerRequest(worker, screenshotDataUrl, captureTimeMs, preferredBackend, modelName, modelId) {
  const requestId = `benchmark-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timeoutId);
      worker.removeEventListener("message", onMessage);
      worker.removeEventListener("error", onError);
    };
    const timeoutId = setTimeout(() => {
      cleanup();
      reject(new Error("Local benchmark inference timed out."));
    }, 60_000);
    function onError() {
      cleanup();
      reject(new Error("The local benchmark worker stopped unexpectedly."));
    }
    function onMessage(event) {
      const message = event.data;
      if (!message || message.requestId !== requestId) return;
      if (message.type === "VISION_STATUS") {
        if (message.stage === "loading-model") setStatus(`Loading ${modelName} · ${message.message}`);
        if (message.stage === "inference-running") setStatus("Running local inference…");
        return;
      }
      cleanup();
      if (message.type === "VISION_ERROR") reject(new Error(message.message));
      else if (message.type === "VISION_RESULT") resolve(message);
      else reject(new Error("Unexpected local worker response."));
    }
    worker.addEventListener("message", onMessage);
    worker.addEventListener("error", onError);
    worker.postMessage({
      type: "INFER_SCREENSHOT",
      requestId,
      screenshotDataUrl,
      preferredBackend,
      modelId,
      viewport,
      captureTimeMs,
    });
  });
}

async function runBenchmarkPass(annotations, preferredBackend, profile, pages = annotations.pages) {
  const frame = document.createElement("iframe");
  frame.setAttribute("aria-hidden", "true");
  frame.style.cssText = "position:fixed;left:-20000px;top:0;width:1280px;height:900px;border:0;opacity:0;pointer-events:none;";
  document.body.append(frame);
  const worker = new Worker(profile.workerUrl, { type: "module" });
  const results = [];
  try {
    for (const page of pages) {
      setStatus(`Preparing ${preferredBackend.toUpperCase()} · ${page.id}…`);
      const fixture = await resolveFixture(frame, page);
      const imageStartedAt = performance.now();
      let screenshotDataUrl = await imageToDataUrl(page.screenshot);
      const captureTimeMs = performance.now() - imageStartedAt;
      try {
        const visualResult = await createWorkerRequest(worker, screenshotDataUrl, captureTimeMs, preferredBackend, profile.name, profile.modelId);
        const metrics = evaluateDetections(fixture.groundTruth, visualResult.visualDetections, annotations.iouThreshold);
        const comparison = compareDomAndVision(fixture.domElements, visualResult.visualDetections, annotations.iouThreshold);
        results.push({
          pageId: page.id,
          metrics,
          comparison,
          visualPerception: visualResult.visualPerception,
          totalMs: visualResult.visualPerception.metrics.totalMs,
        });
        setStatus(`Completed ${results.length} / ${pages.length} ${preferredBackend.toUpperCase()} pages…`);
      } finally {
        screenshotDataUrl = "";
      }
    }
  } finally {
    worker.terminate();
    frame.remove();
  }
  return results;
}

async function runBenchmark() {
  runButton.disabled = true;
  resultsElement.replaceChildren();
  summaryElement.replaceChildren();
  setStatus("Loading benchmark annotations…");
  const annotationResponse = await fetch("/benchmarks/annotations.json");
  if (!annotationResponse.ok) throw new Error("Benchmark annotations are unavailable.");
  const annotations = await annotationResponse.json();
  const profile = modelProfiles[modelSelect.value];
  if (!profile) throw new Error("The selected model is not available in this build.");
  const selectedBackend = backendSelect.value;
  const pages = selectedBackend === "wasm" ? annotations.pages.slice(0, 1) : annotations.pages;
  const results = [];
  results.push(...await runBenchmarkPass(annotations, selectedBackend, profile, pages));
  renderSummary(results);
  renderResults(results);
  setStatus(`Complete · ${results.length} pages · derived metrics only`, "complete");
}

const modelProfiles = {
  yolos: {
    name: "YOLOS-tiny baseline",
    workerUrl: "/extension/dist/vision/inference-worker.js",
  },
  "ui-grid-probe": {
    name: "Obscura UI Grid Probe",
    modelId: "ui-grid-probe",
    workerUrl: "/extension/dist/vision/ui-probe-worker.js",
  },
  "screenparse-grid-probe": {
    name: "Obscura ScreenParse Grid Probe",
    modelId: "screenparse-grid-probe",
    workerUrl: "/extension/dist/vision/ui-probe-worker.js",
  },
  "multibox-sanity": {
    name: "Obscura Multi-box Sanity",
    modelId: "multibox-sanity",
    workerUrl: "/extension/dist/vision/ui-probe-worker.js",
  },
  "yolox-nano-screenparse": {
    name: "YOLOX-Nano ScreenParse sanity",
    modelId: "yolox-nano-screenparse",
    workerUrl: "/extension/dist/vision/inference-worker.js",
  },
};

runButton.addEventListener("click", () => {
  void runBenchmark().catch((error) => {
    setStatus(error instanceof Error ? error.message : "Benchmark failed.", "error");
  }).finally(() => {
    runButton.disabled = false;
  });
});
