import {
  AutoModelForObjectDetection,
  AutoProcessor,
  LogLevel,
  RawImage,
  env,
} from "@huggingface/transformers";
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
  processor: unknown;
  model: unknown;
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
  env.useWasmCache = true;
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
): Promise<LoadedModel> {
  if (loadedModel) {
    if (preferredBackend && preferredBackend !== loadedModel.backend && loadedModel.backend !== "wasm") {
      throw new Error("The local worker is already initialized with a different backend.");
    }
    postStatus(requestId, "model-ready", "Visual model ready · cached locally");
    return loadedModel;
  }
  if (loadingModel) return loadingModel;

  loadingModel = (async () => {
    configureLocalRuntime();
    postStatus(requestId, "loading-model", "Loading visual model locally…");
    const startedAt = performance.now();
    const processor = await AutoProcessor.from_pretrained(MODEL_ID, {
      local_files_only: true,
    });
    let backend = preferredBackend ?? (await detectInferenceBackend(workerScope));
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
  const modelReused = Boolean(loadedModel);
  const modelInfo = await loadModel(request.requestId, request.preferredBackend);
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
