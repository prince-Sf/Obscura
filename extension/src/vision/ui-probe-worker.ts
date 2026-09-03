import { env, InferenceSession, Tensor, type InferenceSessionLike } from "onnxruntime-web/webgpu";
import type {
  InferenceBackend,
  VisualDetection,
  VisualInferenceError,
  VisualInferenceRequest,
  VisualInferenceResult,
  VisualInferenceStatusEvent,
  VisualPerceptionInfo,
} from "../shared/types";
import { detectInferenceBackend } from "./backend-selection";
import { imageBoxToViewport, type ImageBox } from "./coordinates";

const IMAGE_SIZE = 128;
const GRID_SIZE = 8;
const POOL_SIZE = 4;
const CLASS_COUNT = 10;
const CONFIDENCE_THRESHOLD = 0.03;
const IOU_THRESHOLD = 0.5;
const MAX_DETECTIONS = 32;
const CLASSES = [
  "button",
  "text_input",
  "checkbox",
  "radio",
  "select",
  "link",
  "image",
  "navigation",
  "text",
  "container",
] as const;

const MODEL_CONFIGS = {
  "ui-grid-probe": {
    name: "obscura-ui-grid-probe",
    version: "sanity-1",
    sizeBytes: 8_658,
    slotsPerCell: 1,
    path: "../models/ui-grid-probe/onnx/ui_grid_probe.onnx",
  },
  "screenparse-grid-probe": {
    name: "obscura-screenparse-grid-probe",
    version: "pilot-1",
    sizeBytes: 16_851,
    slotsPerCell: 1,
    path: "../models/screenparse-grid-probe/onnx/obscura_screenparse_grid_probe.onnx",
  },
  "multibox-sanity": {
    name: "obscura-multibox-sanity",
    version: "sanity-1",
    sizeBytes: 24_699,
    slotsPerCell: 3,
    path: "../models/multibox-sanity/onnx/obscura_multibox_sanity.onnx",
  },
} as const;
type GridModelId = keyof typeof MODEL_CONFIGS;

interface UiProbeWorkerScope {
  navigator?: { gpu?: { requestAdapter?: () => Promise<unknown> } };
  location: { href: string; origin: string };
  atob(value: string): string;
  postMessage(message: VisualInferenceStatusEvent | VisualInferenceResult | VisualInferenceError): void;
  onmessage: ((event: MessageEvent<VisualInferenceRequest>) => void) | null;
}

interface LoadedModel {
  session: InferenceSessionLike;
  backend: InferenceBackend;
  modelInitializationMs: number;
  modelId: GridModelId;
}

const workerScope = globalThis as unknown as UiProbeWorkerScope;
let loadedModel: LoadedModel | undefined;
let loadingModel: Promise<LoadedModel> | undefined;

function postStatus(requestId: string, stage: VisualInferenceStatusEvent["stage"], message: string): void {
  workerScope.postMessage({ type: "VISION_STATUS", requestId, stage, message });
}

function safeErrorMessage(error: unknown): string {
  if (!(error instanceof Error)) return "UI visual perception failed.";
  return error.message.replace(/\s+/g, " ").trim().slice(0, 180) || "UI visual perception failed.";
}

function configureRuntime(): void {
  if (!env.wasm) env.wasm = {};
  env.wasm.proxy = false;
  env.wasm.wasmPaths = {
    mjs: new URL("../runtime/ort-wasm-simd-threaded.jsep.mjs", workerScope.location.href).href,
    wasm: new URL("../runtime/ort-wasm-simd-threaded.jsep.wasm", workerScope.location.href).href,
  };
}

function dataUrlToBlob(dataUrl: string): Blob {
  const match = /^data:(image\/(?:png|jpeg|jpg));base64,([A-Za-z0-9+/=\s]+)$/i.exec(dataUrl);
  if (!match) throw new Error("The captured image format is not supported.");
  const binary = workerScope.atob(match[2]);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return new Blob([bytes], { type: match[1] });
}

async function captureFeatures(dataUrl: string): Promise<{
  features: Float32Array;
  width: number;
  height: number;
  imageDecodeMs: number;
  preprocessingMs: number;
}> {
  const decodeStartedAt = performance.now();
  const bitmap = await createImageBitmap(dataUrlToBlob(dataUrl));
  const imageDecodeMs = performance.now() - decodeStartedAt;
  const preprocessingStartedAt = performance.now();
  const canvas = new OffscreenCanvas(IMAGE_SIZE, IMAGE_SIZE);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) {
    bitmap.close();
    throw new Error("The browser does not expose a local image-processing context.");
  }
  context.drawImage(bitmap, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  bitmap.close();
  const pixels = context.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;
  const cellSize = IMAGE_SIZE / GRID_SIZE;
  const blockSize = cellSize / POOL_SIZE;
  const features = new Float32Array(GRID_SIZE * GRID_SIZE * POOL_SIZE * POOL_SIZE * 3);
  let featureIndex = 0;
  for (let row = 0; row < GRID_SIZE; row += 1) {
    for (let column = 0; column < GRID_SIZE; column += 1) {
      for (let pooledRow = 0; pooledRow < POOL_SIZE; pooledRow += 1) {
        for (let pooledColumn = 0; pooledColumn < POOL_SIZE; pooledColumn += 1) {
          const startX = column * cellSize + pooledColumn * blockSize;
          const startY = row * cellSize + pooledRow * blockSize;
          const endX = column * cellSize + (pooledColumn + 1) * blockSize;
          const endY = row * cellSize + (pooledRow + 1) * blockSize;
          const sums = [0, 0, 0];
          let count = 0;
          for (let y = Math.floor(startY); y < Math.ceil(endY); y += 1) {
            for (let x = Math.floor(startX); x < Math.ceil(endX); x += 1) {
              const pixelIndex = (y * IMAGE_SIZE + x) * 4;
              sums[0] += pixels[pixelIndex] / 255;
              sums[1] += pixels[pixelIndex + 1] / 255;
              sums[2] += pixels[pixelIndex + 2] / 255;
              count += 1;
            }
          }
          features[featureIndex++] = sums[0] / count;
          features[featureIndex++] = sums[1] / count;
          features[featureIndex++] = sums[2] / count;
        }
      }
    }
  }
  return {
    features,
    width: bitmap.width,
    height: bitmap.height,
    imageDecodeMs,
    preprocessingMs: performance.now() - preprocessingStartedAt,
  };
}

async function createSession(backend: InferenceBackend, modelId: GridModelId): Promise<InferenceSessionLike> {
  const executionProviders = backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
  return InferenceSession.create(
    new URL(MODEL_CONFIGS[modelId].path, workerScope.location.href).href,
    { executionProviders },
  );
}

async function loadModel(requestId: string, preferredBackend?: InferenceBackend, requestedModelId?: string): Promise<LoadedModel> {
  const modelId: GridModelId = requestedModelId === "screenparse-grid-probe"
    ? "screenparse-grid-probe"
    : requestedModelId === "multibox-sanity"
      ? "multibox-sanity"
      : "ui-grid-probe";
  const modelConfig = MODEL_CONFIGS[modelId];
  if (loadedModel && loadedModel.modelId === modelId) {
    postStatus(requestId, "model-ready", `${modelConfig.name} ready · ${loadedModel.backend.toUpperCase()} · cached locally`);
    return loadedModel;
  }
  if (loadingModel) return loadingModel;
  loadingModel = (async () => {
    configureRuntime();
    postStatus(requestId, "loading-model", `Loading ${modelConfig.name} locally…`);
    const startedAt = performance.now();
    let backend = preferredBackend ?? (await detectInferenceBackend(workerScope));
    let session: InferenceSessionLike;
    try {
      session = await createSession(backend, modelId);
    } catch (error) {
      if (backend !== "webgpu") throw error;
      backend = "wasm";
      session = await createSession(backend, modelId);
    }
    loadedModel = { session, backend, modelInitializationMs: performance.now() - startedAt, modelId };
    postStatus(requestId, "model-ready", `${modelConfig.name} ready · ${backend.toUpperCase()}`);
    return loadedModel;
  })();
  try {
    return await loadingModel;
  } finally {
    loadingModel = undefined;
  }
}

function sigmoid(value: number): number {
  return 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, value))));
}

function iou(first: ImageBox, second: ImageBox): number {
  const left = Math.max(first.xmin, second.xmin);
  const top = Math.max(first.ymin, second.ymin);
  const right = Math.min(first.xmax, second.xmax);
  const bottom = Math.min(first.ymax, second.ymax);
  const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
  const firstArea = Math.max(0, first.xmax - first.xmin) * Math.max(0, first.ymax - first.ymin);
  const secondArea = Math.max(0, second.xmax - second.xmin) * Math.max(0, second.ymax - second.ymin);
  const union = firstArea + secondArea - intersection;
  return union > 0 ? intersection / union : 0;
}

function postprocess(data: Float32Array, imageWidth: number, imageHeight: number, viewport: VisualInferenceRequest["viewport"], backend: InferenceBackend, modelId: GridModelId): VisualDetection[] {
  const cellSize = IMAGE_SIZE / GRID_SIZE;
  const slotsPerCell = MODEL_CONFIGS[modelId].slotsPerCell;
  const outputSize = 1 + CLASS_COUNT + 4;
  if (data.length < GRID_SIZE * GRID_SIZE * slotsPerCell * outputSize) {
    throw new Error("The UI detector returned an incomplete output tensor.");
  }
  const raw: Array<{ label: string; confidence: number; box: ImageBox }> = [];
  for (let cell = 0; cell < GRID_SIZE * GRID_SIZE; cell += 1) {
    for (let slot = 0; slot < slotsPerCell; slot += 1) {
      const offset = (cell * slotsPerCell + slot) * outputSize;
    const objectness = sigmoid(data[offset]);
    let classIndex = 0;
    let classMax = Number.NEGATIVE_INFINITY;
    let classTotal = 0;
    const classLogits = new Array<number>(CLASS_COUNT);
    for (let index = 0; index < CLASS_COUNT; index += 1) {
      classLogits[index] = data[offset + 1 + index];
      classMax = Math.max(classMax, classLogits[index]);
    }
    for (let index = 0; index < CLASS_COUNT; index += 1) {
      classLogits[index] = Math.exp(classLogits[index] - classMax);
      classTotal += classLogits[index];
    }
    for (let index = 1; index < CLASS_COUNT; index += 1) {
      if (classLogits[index] > classLogits[classIndex]) classIndex = index;
    }
    const confidence = objectness * (classLogits[classIndex] / classTotal);
    if (confidence < CONFIDENCE_THRESHOLD) continue;
    const row = Math.floor(cell / GRID_SIZE);
    const column = cell % GRID_SIZE;
    const centerX = (column + sigmoid(data[offset + 1 + CLASS_COUNT])) * cellSize;
    const centerY = (row + sigmoid(data[offset + 2 + CLASS_COUNT])) * cellSize;
    const width = sigmoid(data[offset + 3 + CLASS_COUNT]) * IMAGE_SIZE;
    const height = sigmoid(data[offset + 4 + CLASS_COUNT]) * IMAGE_SIZE;
    raw.push({
      label: CLASSES[classIndex],
      confidence,
      box: { xmin: centerX - width / 2, ymin: centerY - height / 2, xmax: centerX + width / 2, ymax: centerY + height / 2 },
    });
    }
  }
  const selected: typeof raw = [];
  for (const candidate of raw.sort((first, second) => second.confidence - first.confidence)) {
    if (selected.some((item) => item.label === candidate.label && iou(item.box, candidate.box) >= IOU_THRESHOLD)) continue;
    selected.push(candidate);
    if (selected.length >= MAX_DETECTIONS) break;
  }
  return selected.map((item, index) => ({
    id: `visual-ui-${String(index + 1).padStart(3, "0")}`,
    type: item.label,
    label: item.label,
    confidence: Math.max(0, Math.min(1, item.confidence)),
    bbox: imageBoxToViewport(item.box, { width: imageWidth, height: imageHeight }, viewport),
    source: "vision",
    model: MODEL_CONFIGS[modelId].name,
    modelVersion: MODEL_CONFIGS[modelId].version,
    backend,
  }));
}

async function infer(request: VisualInferenceRequest): Promise<void> {
  const startedAt = performance.now();
  const modelReused = Boolean(loadedModel);
  const model = await loadModel(request.requestId, request.preferredBackend, request.modelId);
  postStatus(request.requestId, "inference-running", "UI visual inference running locally…");
  const prepared = await captureFeatures(request.screenshotDataUrl);
  const inferenceStartedAt = performance.now();
  const input = new Tensor("float32", prepared.features, [1, GRID_SIZE * GRID_SIZE, POOL_SIZE * POOL_SIZE * 3]);
  const outputs = await model.session.run({ features: input });
  const inferenceMs = performance.now() - inferenceStartedAt;
  const postprocessingStartedAt = performance.now();
  const outputName = model.session.outputNames[0] ?? "logits";
  const output = outputs[outputName];
  if (!output) throw new Error("The UI detector returned no output tensor.");
  const visualDetections = postprocess(output.data, prepared.width, prepared.height, request.viewport, model.backend, model.modelId);
  const postprocessingMs = performance.now() - postprocessingStartedAt;
  const visualPerception: VisualPerceptionInfo = {
    status: "complete",
    model: MODEL_CONFIGS[model.modelId].name,
    modelVersion: MODEL_CONFIGS[model.modelId].version,
    backend: model.backend,
    metrics: {
      screenshotCaptureMs: Math.max(0, request.captureTimeMs),
      imageDecodeMs: prepared.imageDecodeMs,
      preprocessingMs: prepared.preprocessingMs,
      modelInitializationMs: model.modelInitializationMs,
      inferenceMs,
      postprocessingMs,
      totalMs: Math.max(0, request.captureTimeMs) + (performance.now() - startedAt),
      imageWidth: prepared.width,
      imageHeight: prepared.height,
      modelSizeBytes: MODEL_CONFIGS[model.modelId].sizeBytes,
      modelReused,
    },
  };
  workerScope.postMessage({ type: "VISION_RESULT", requestId: request.requestId, visualDetections, visualPerception });
  postStatus(request.requestId, "complete", `UI visual inference complete · ${visualDetections.length} detections`);
}

workerScope.onmessage = (event) => {
  const request = event.data;
  if (!request || request.type !== "INFER_SCREENSHOT") return;
  void infer(request)
    .catch((error: unknown) => workerScope.postMessage({ type: "VISION_ERROR", requestId: request.requestId, message: safeErrorMessage(error) }))
    .finally(() => {
      request.screenshotDataUrl = "";
    });
};
