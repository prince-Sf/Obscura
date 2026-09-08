import {
  AutoModelForObjectDetection,
  AutoProcessor,
  LogLevel,
  RawImage,
  env,
} from "@huggingface/transformers";
import { env as onnxEnv, InferenceSession, Tensor, type InferenceSessionLike } from "onnxruntime-web/webgpu";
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

const MODEL_ID = "Xenova/yolos-tiny";
const MODEL_VERSION = "q4-onnx-local";
const MODEL_SIZE_BYTES = 7_809_003;
const YOLOX_MODEL_ID = "yolox-nano-screenparse";
const YOLOX_MODEL_VERSION = "yolox-0.3.0-screenparse-sanity-1";
const YOLOX_MODEL_SIZE_BYTES = 3_759_992;
const YOLOX_MODEL_PATH = "../models/yolox-nano-screenparse/onnx/obscura_yolox_nano_screenparse.onnx";
const YOLOX_IMAGE_SIZE = 416;
const YOLOX_CLASS_NAMES = [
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
const YOLOX_DETECTION_THRESHOLD = 0.01;
const YOLOX_NMS_THRESHOLD = 0.65;
const DETECTION_THRESHOLD = 0.35;
const MAX_DETECTIONS = 32;

interface VisionWorkerScope {
  navigator?: {
    gpu?: {
      requestAdapter?: () => Promise<unknown>;
    };
  };
  location: { href: string; origin: string };
  atob(value: string): string;
  postMessage(message: VisualInferenceStatusEvent | VisualInferenceResult | VisualInferenceError): void;
  onmessage: ((event: MessageEvent<VisualInferenceRequest>) => void) | null;
}

interface LoadedModel {
  modelId: "yolos-tiny" | "yolox-nano-screenparse";
  processor?: unknown;
  model?: unknown;
  session?: InferenceSessionLike;
  backend: InferenceBackend;
  modelInitializationMs: number;
  idToLabel: Record<string, string>;
}

interface ProcessedDetection {
  boxes: number[][];
  classes: number[];
  scores: number[];
}

const workerScope = globalThis as unknown as VisionWorkerScope;
let loadedModel: LoadedModel | undefined;
let loadingModel: Promise<LoadedModel> | undefined;

function configureLocalRuntime(): void {
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.useBrowserCache = true;
  // Transformers.js turns the WASM factory into a blob URL when this is true.
  // Chrome MV3 extension pages/workers cannot dynamically import that blob;
  // load the packaged extension-local .mjs runtime directly instead.
  env.useWasmCache = false;
  env.localModelPath = new URL("../models/", workerScope.location.href).href;
  env.logLevel = LogLevel.ERROR;

  const originalFetch = env.fetch;
  if (!originalFetch) throw new Error("The browser does not expose a local resource loader.");
  env.fetch = async (input, init) => {
    const resourceUrl = typeof input === "string" ? input : input instanceof URL ? input.href : String(input);
    const sameOrigin = resourceUrl.startsWith(`${workerScope.location.origin}/`);
    if (!sameOrigin && !/^(blob|data):/i.test(resourceUrl)) {
      throw new Error("Local visual perception refused a non-local resource.");
    }
    return originalFetch(input, init);
  };

  const onnxEnvironment = env.backends.onnx as unknown as {
    wasm?: {
      wasmPaths?: { mjs: string; wasm: string };
      proxy?: boolean;
    };
  };
  onnxEnvironment.wasm ??= {};
  onnxEnvironment.wasm.wasmPaths = {
    mjs: new URL("../runtime/ort-wasm-simd-threaded.jsep.mjs", workerScope.location.href).href,
    wasm: new URL("../runtime/ort-wasm-simd-threaded.jsep.wasm", workerScope.location.href).href,
  };
  onnxEnvironment.wasm.proxy = false;
  onnxEnv.wasm ??= {};
  onnxEnv.wasm.wasmPaths = {
    mjs: new URL("../runtime/ort-wasm-simd-threaded.jsep.mjs", workerScope.location.href).href,
    wasm: new URL("../runtime/ort-wasm-simd-threaded.jsep.wasm", workerScope.location.href).href,
  };
  onnxEnv.wasm.proxy = false;
}

function postStatus(
  requestId: string,
  stage: VisualInferenceStatusEvent["stage"],
  message: string,
): void {
  workerScope.postMessage({
    type: "VISION_STATUS",
    requestId,
    stage,
    message,
  });
}

function safeErrorMessage(error: unknown): string {
  if (!(error instanceof Error)) return "Visual perception failed.";
  const message = error.message.replace(/\s+/g, " ").trim().slice(0, 180);
  return message || "Visual perception failed.";
}

function dataUrlToBlob(dataUrl: string): Blob {
  const match = /^data:(image\/(?:png|jpeg|jpg));base64,([A-Za-z0-9+/=\s]+)$/.exec(dataUrl);
  if (!match) throw new Error("The captured image format is not supported.");

  const binary = workerScope.atob(match[2]);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new Blob([bytes], { type: match[1] });
}

async function loadModel(
  requestId: string,
  preferredBackend?: InferenceBackend,
  requestedModelId?: VisualInferenceRequest["modelId"] | "yolos-tiny",
): Promise<LoadedModel> {
  const modelId = requestedModelId === YOLOX_MODEL_ID ? YOLOX_MODEL_ID : "yolos-tiny";
  if (loadedModel) {
    if (loadedModel.modelId !== modelId) {
      throw new Error("The local visual worker is already initialized with another model.");
    }
    if (preferredBackend && preferredBackend !== loadedModel.backend && loadedModel.backend !== "wasm") {
      throw new Error("The local worker is already initialized with a different backend.");
    }
    postStatus(requestId, "model-ready", "Visual model ready · cached locally");
    return loadedModel;
  }
  if (loadingModel) return loadingModel;

  loadingModel = (async () => {
    configureLocalRuntime();
    postStatus(requestId, "loading-model", `Loading ${modelId} locally…`);
    const startedAt = performance.now();
    let backend = preferredBackend ?? (await detectInferenceBackend(workerScope));

    if (modelId === YOLOX_MODEL_ID) {
      const createSession = (selectedBackend: InferenceBackend) => InferenceSession.create(
        new URL(YOLOX_MODEL_PATH, workerScope.location.href).href,
        { executionProviders: selectedBackend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"] },
      );
      let session: InferenceSessionLike;
      try {
        session = await createSession(backend);
      } catch (error) {
        if (backend !== "webgpu") throw error;
        backend = "wasm";
        session = await createSession(backend);
      }
      loadedModel = {
        modelId,
        session,
        backend,
        modelInitializationMs: performance.now() - startedAt,
        idToLabel: {},
      };
      postStatus(requestId, "model-ready", `YOLOX-Nano visual model ready · ${backend.toUpperCase()}`);
      return loadedModel;
    }

    const processor = await AutoProcessor.from_pretrained(MODEL_ID, {
      local_files_only: true,
    });
    let model: unknown;

    try {
      model = await AutoModelForObjectDetection.from_pretrained(MODEL_ID, {
        local_files_only: true,
        device: backend,
        dtype: "q4",
      });
    } catch (error) {
      if (backend !== "webgpu") throw error;
      backend = "wasm";
      model = await AutoModelForObjectDetection.from_pretrained(MODEL_ID, {
        local_files_only: true,
        device: backend,
        dtype: "q4",
      });
    }

    const modelConfig = (model as { config?: { id2label?: Record<string, string> } }).config;
    loadedModel = {
      modelId: "yolos-tiny",
      processor,
      model,
      backend,
      modelInitializationMs: performance.now() - startedAt,
      idToLabel: modelConfig?.id2label ?? {},
    };
    postStatus(requestId, "model-ready", `Visual model ready · ${backend.toUpperCase()}`);
    return loadedModel;
  })();

  try {
    return await loadingModel;
  } finally {
    loadingModel = undefined;
  }
}

interface PreparedYoloXImage {
  data: Float32Array;
  width: number;
  height: number;
  imageDecodeMs: number;
  preprocessingMs: number;
}

async function prepareYoloXImage(dataUrl: string): Promise<PreparedYoloXImage> {
  const decodeStartedAt = performance.now();
  const bitmap = await createImageBitmap(dataUrlToBlob(dataUrl));
  const imageDecodeMs = performance.now() - decodeStartedAt;
  const preprocessingStartedAt = performance.now();
  const canvas = new OffscreenCanvas(YOLOX_IMAGE_SIZE, YOLOX_IMAGE_SIZE);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) {
    bitmap.close();
    throw new Error("The browser does not expose a local image-processing context.");
  }
  context.fillStyle = "rgb(114, 114, 114)";
  context.fillRect(0, 0, YOLOX_IMAGE_SIZE, YOLOX_IMAGE_SIZE);
  const scale = Math.min(YOLOX_IMAGE_SIZE / bitmap.width, YOLOX_IMAGE_SIZE / bitmap.height);
  context.drawImage(
    bitmap,
    0,
    0,
    // Match the pinned YOLOX preproc implementation's int() truncation.
    Math.max(1, Math.floor(bitmap.width * scale)),
    Math.max(1, Math.floor(bitmap.height * scale)),
  );
  const pixels = context.getImageData(0, 0, YOLOX_IMAGE_SIZE, YOLOX_IMAGE_SIZE).data;
  const data = new Float32Array(3 * YOLOX_IMAGE_SIZE * YOLOX_IMAGE_SIZE);
  const planeSize = YOLOX_IMAGE_SIZE * YOLOX_IMAGE_SIZE;
  for (let index = 0; index < planeSize; index += 1) {
    const pixelIndex = index * 4;
    // Official YOLOX preprocessing consumes BGR float32 pixels in 0..255.
    data[index] = pixels[pixelIndex + 2];
    data[planeSize + index] = pixels[pixelIndex + 1];
    data[2 * planeSize + index] = pixels[pixelIndex];
  }
  const width = bitmap.width;
  const height = bitmap.height;
  bitmap.close();
  return {
    data,
    width,
    height,
    imageDecodeMs,
    preprocessingMs: performance.now() - preprocessingStartedAt,
  };
}

function postprocessYoloX(
  data: Float32Array,
  imageWidth: number,
  imageHeight: number,
  viewport: VisualInferenceRequest["viewport"],
  backend: InferenceBackend,
): VisualDetection[] {
  const boxIoU = (first: ImageBox, second: ImageBox): number => {
    const left = Math.max(first.xmin, second.xmin);
    const top = Math.max(first.ymin, second.ymin);
    const right = Math.min(first.xmax, second.xmax);
    const bottom = Math.min(first.ymax, second.ymax);
    const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
    const firstArea = Math.max(0, first.xmax - first.xmin) * Math.max(0, first.ymax - first.ymin);
    const secondArea = Math.max(0, second.xmax - second.xmin) * Math.max(0, second.ymax - second.ymin);
    const union = firstArea + secondArea - intersection;
    return union > 0 ? intersection / union : 0;
  };
  const outputSize = 5 + YOLOX_CLASS_NAMES.length;
  if (data.length % outputSize !== 0) throw new Error("The YOLOX detector returned an invalid output tensor.");
  const scale = Math.min(YOLOX_IMAGE_SIZE / imageWidth, YOLOX_IMAGE_SIZE / imageHeight);
  const raw: Array<{ label: string; classIndex: number; confidence: number; box: ImageBox }> = [];
  for (let offset = 0; offset < data.length; offset += outputSize) {
    const objectness = data[offset + 4];
    let classIndex = 0;
    for (let index = 1; index < YOLOX_CLASS_NAMES.length; index += 1) {
      if (data[offset + 5 + index] > data[offset + 5 + classIndex]) classIndex = index;
    }
    const confidence = objectness * data[offset + 5 + classIndex];
    if (!Number.isFinite(confidence) || confidence < YOLOX_DETECTION_THRESHOLD) continue;
    const centerX = data[offset] / scale;
    const centerY = data[offset + 1] / scale;
    const width = data[offset + 2] / scale;
    const height = data[offset + 3] / scale;
    raw.push({
      label: YOLOX_CLASS_NAMES[classIndex],
      classIndex,
      confidence,
      box: {
        xmin: Math.max(0, Math.min(imageWidth, centerX - width / 2)),
        ymin: Math.max(0, Math.min(imageHeight, centerY - height / 2)),
        xmax: Math.max(0, Math.min(imageWidth, centerX + width / 2)),
        ymax: Math.max(0, Math.min(imageHeight, centerY + height / 2)),
      },
    });
  }
  const selected: typeof raw = [];
  for (const candidate of raw.sort((first, second) => second.confidence - first.confidence)) {
    if (selected.some((item) => item.classIndex === candidate.classIndex && boxIoU(item.box, candidate.box) >= YOLOX_NMS_THRESHOLD)) continue;
    selected.push(candidate);
    if (selected.length >= MAX_DETECTIONS) break;
  }
  return selected.map((item, index) => ({
    id: `visual-${String(index + 1).padStart(3, "0")}`,
    type: item.label,
    label: item.label,
    confidence: Math.max(0, Math.min(1, item.confidence)),
    bbox: imageBoxToViewport(item.box, { width: imageWidth, height: imageHeight }, viewport),
    source: "vision",
    model: YOLOX_MODEL_ID,
    modelVersion: YOLOX_MODEL_VERSION,
    backend,
  }));
}

async function inferYoloX(
  request: VisualInferenceRequest,
  modelInfo: LoadedModel,
  totalStartedAt: number,
  modelReused: boolean,
): Promise<void> {
  if (!modelInfo.session) throw new Error("The YOLOX model session is unavailable.");
  postStatus(request.requestId, "inference-running", "YOLOX-Nano inference running locally…");
  const prepared = await prepareYoloXImage(request.screenshotDataUrl);
  const inferenceStartedAt = performance.now();
  const inputName = modelInfo.session.inputNames[0] ?? "images";
  const outputs = await modelInfo.session.run({
    [inputName]: new Tensor("float32", prepared.data, [1, 3, YOLOX_IMAGE_SIZE, YOLOX_IMAGE_SIZE]),
  });
  const inferenceMs = performance.now() - inferenceStartedAt;
  const postprocessingStartedAt = performance.now();
  const outputName = modelInfo.session.outputNames[0] ?? "output";
  const output = outputs[outputName];
  if (!output) throw new Error("The YOLOX detector returned no output tensor.");
  const visualDetections = postprocessYoloX(output.data, prepared.width, prepared.height, request.viewport, modelInfo.backend);
  const postprocessingMs = performance.now() - postprocessingStartedAt;
  const visualPerception: VisualPerceptionInfo = {
    status: "complete",
    model: YOLOX_MODEL_ID,
    modelVersion: YOLOX_MODEL_VERSION,
    backend: modelInfo.backend,
    metrics: {
      screenshotCaptureMs: Math.max(0, request.captureTimeMs),
      imageDecodeMs: prepared.imageDecodeMs,
      preprocessingMs: prepared.preprocessingMs,
      modelInitializationMs: modelInfo.modelInitializationMs,
      inferenceMs,
      postprocessingMs,
      totalMs: Math.max(0, request.captureTimeMs) + (performance.now() - totalStartedAt),
      imageWidth: prepared.width,
      imageHeight: prepared.height,
      modelSizeBytes: YOLOX_MODEL_SIZE_BYTES,
      modelReused,
    },
  };
  workerScope.postMessage({ type: "VISION_RESULT", requestId: request.requestId, visualDetections, visualPerception });
  postStatus(request.requestId, "complete", `YOLOX-Nano inference complete · ${visualDetections.length} detections`);
}

function normalizeLabel(label: string): string {
  return label.trim().toLowerCase().replace(/\s+/g, "_").slice(0, 80) || "object";
}

function safeDetections(
  processed: ProcessedDetection | undefined,
  modelInfo: LoadedModel,
  imageWidth: number,
  imageHeight: number,
  viewport: VisualInferenceRequest["viewport"],
): VisualDetection[] {
  if (!processed) return [];
  const detections: VisualDetection[] = [];
  for (let index = 0; index < Math.min(processed.boxes.length, MAX_DETECTIONS); index += 1) {
    const rawBox = processed.boxes[index];
    const score = Number(processed.scores[index]);
    const classIndex = Number(processed.classes[index]);
    if (!Array.isArray(rawBox) || rawBox.length < 4 || !Number.isFinite(score)) continue;
    const bbox = imageBoxToViewport(
      {
        xmin: Number(rawBox[0]),
        ymin: Number(rawBox[1]),
        xmax: Number(rawBox[2]),
        ymax: Number(rawBox[3]),
      } satisfies ImageBox,
      { width: imageWidth, height: imageHeight },
      { width: viewport.width, height: viewport.height },
    );
    if (bbox.width <= 0 || bbox.height <= 0) continue;

    const label = modelInfo.idToLabel[String(classIndex)] ?? `class-${classIndex}`;
    detections.push({
      id: `visual-${String(detections.length + 1).padStart(3, "0")}`,
      type: normalizeLabel(label),
      label: label.slice(0, 80),
      confidence: Math.max(0, Math.min(1, score)),
      bbox,
      source: "vision",
      model: MODEL_ID,
      modelVersion: MODEL_VERSION,
      backend: modelInfo.backend,
    });
  }
  return detections;
}

async function infer(request: VisualInferenceRequest): Promise<void> {
  const totalStartedAt = performance.now();
  const requestedModelId = request.modelId === YOLOX_MODEL_ID ? YOLOX_MODEL_ID : "yolos-tiny";
  const modelReused = Boolean(loadedModel?.modelId === requestedModelId);
  const modelInfo = await loadModel(request.requestId, request.preferredBackend, requestedModelId);
  if (modelInfo.modelId === YOLOX_MODEL_ID) {
    await inferYoloX(request, modelInfo, totalStartedAt, modelReused);
    return;
  }
  postStatus(request.requestId, "inference-running", "Visual inference running locally…");

  const decodeStartedAt = performance.now();
  const image = await RawImage.fromBlob(dataUrlToBlob(request.screenshotDataUrl));
  const imageDecodeMs = performance.now() - decodeStartedAt;

  const preprocessingStartedAt = performance.now();
  const processorCall = modelInfo.processor as (input: RawImage) => Promise<unknown>;
  const inputs = await processorCall(image);
  const preprocessingMs = performance.now() - preprocessingStartedAt;

  const inferenceStartedAt = performance.now();
  const modelCall = modelInfo.model as (input: unknown) => Promise<unknown>;
  const outputs = await modelCall(inputs);
  const inferenceMs = performance.now() - inferenceStartedAt;

  const postprocessingStartedAt = performance.now();
  const imageProcessor = (modelInfo.processor as {
    image_processor?: {
      post_process_object_detection?: (
        output: unknown,
        threshold: number,
        targetSizes: [number, number][],
      ) => unknown[];
    };
  }).image_processor;
  if (!imageProcessor?.post_process_object_detection) {
    throw new Error("The local model does not expose object-detection postprocessing.");
  }
  const processed = imageProcessor.post_process_object_detection(
    outputs,
    DETECTION_THRESHOLD,
    [[image.height, image.width]],
  )[0] as ProcessedDetection | undefined;
  const visualDetections = safeDetections(
    processed,
    modelInfo,
    image.width,
    image.height,
    request.viewport,
  );
  const postprocessingMs = performance.now() - postprocessingStartedAt;

  const visualPerception: VisualPerceptionInfo = {
    status: "complete",
    model: MODEL_ID,
    modelVersion: MODEL_VERSION,
    backend: modelInfo.backend,
    metrics: {
      screenshotCaptureMs: Math.max(0, request.captureTimeMs),
      imageDecodeMs,
      preprocessingMs,
      modelInitializationMs: modelInfo.modelInitializationMs,
      inferenceMs,
      postprocessingMs,
      totalMs: Math.max(0, request.captureTimeMs) + (performance.now() - totalStartedAt),
      imageWidth: image.width,
      imageHeight: image.height,
      modelSizeBytes: MODEL_SIZE_BYTES,
      modelReused,
    },
  };

  workerScope.postMessage({
    type: "VISION_RESULT",
    requestId: request.requestId,
    visualDetections,
    visualPerception,
  });
  postStatus(request.requestId, "complete", `Visual inference complete · ${visualDetections.length} detections`);
}

workerScope.onmessage = (event) => {
  const request = event.data;
  if (!request || request.type !== "INFER_SCREENSHOT") return;
  void infer(request)
    .catch((error: unknown) => {
      workerScope.postMessage({
        type: "VISION_ERROR",
        requestId: request.requestId,
        message: safeErrorMessage(error),
      });
    })
    .finally(() => {
      // Drop the cloned screenshot reference as soon as this request finishes.
      request.screenshotDataUrl = "";
    });
};
