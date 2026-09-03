export type CandidateAvailability =
  | "baseline-installed"
  | "sanity-installed"
  | "real-data-pilot-installed"
  | "browser-compatible-unverified"
  | "native-only"
  | "gated-native-only";

export interface VisionModelCandidate {
  id: string;
  name: string;
  task: "object-detection";
  sourceUrl: string;
  license: string | null;
  approximateRepoSizeMb: number | null;
  approximateModelSizeMb: number | null;
  weightsFormat: string;
  onnxCompatibility: "verified-local" | "documented" | "not-verified";
  transformersJsCompatibility: "verified-local" | "documented" | "not-verified";
  webGpuCompatibility: "verified-local" | "plausible" | "not-verified";
  wasmCompatibility: "verified-local" | "plausible" | "not-verified" | "probe-timeout";
  uiSuitability: "baseline-only" | "general-detector" | "forms-only" | "strong-ui-match" | "prototype-ui-match";
  availability: CandidateAvailability;
  advantages: string[];
  disadvantages: string[];
}

/**
 * Evidence-backed candidate registry for the Phase 4A benchmark.
 * “Verified” means exercised by this repository, not inferred from a model card.
 */
export const VISION_MODEL_CATALOG: VisionModelCandidate[] = [
  {
    id: "yolos-tiny-local-q4",
    name: "YOLOS-tiny (local q4)",
    task: "object-detection",
    sourceUrl: "https://huggingface.co/Xenova/yolos-tiny",
    license: null,
    approximateRepoSizeMb: null,
    approximateModelSizeMb: 7.81,
    weightsFormat: "local ONNX q4",
    onnxCompatibility: "verified-local",
    transformersJsCompatibility: "verified-local",
    webGpuCompatibility: "verified-local",
    wasmCompatibility: "probe-timeout",
    uiSuitability: "baseline-only",
    availability: "baseline-installed",
    advantages: ["small checked-in ONNX artifact", "local Transformers.js object-detection path", "WebGPU/WASM worker path"],
    disadvantages: ["COCO-oriented labels", "not trained for browser UI controls", "zero-box UI smoke result is possible"],
  },
  {
    id: "obscura-ui-grid-probe",
    name: "Obscura UI Grid Probe (sanity artifact)",
    task: "object-detection",
    sourceUrl: "local://training/ui-grid-probe",
    license: "Obscura project prototype",
    approximateRepoSizeMb: null,
    approximateModelSizeMb: 0.009,
    weightsFormat: "local ONNX · compact grid MLP",
    onnxCompatibility: "verified-local",
    transformersJsCompatibility: "not-verified",
    webGpuCompatibility: "verified-local",
    wasmCompatibility: "plausible",
    uiSuitability: "prototype-ui-match",
    availability: "real-data-pilot-installed",
    advantages: ["small checked-in ONNX artifact", "browser worker path", "focused Obscura taxonomy and reproducible export"],
    disadvantages: ["trained only on procedural sanity data", "not evidence of real-world UI accuracy", "must be retrained on licensed real UI data"],
  },
  {
    id: "obscura-screenparse-grid-probe",
    name: "Obscura ScreenParse Grid Probe (real-data pilot)",
    task: "object-detection",
    sourceUrl: "https://huggingface.co/datasets/docling-project/screenparse",
    license: "CC-BY-4.0 dataset · Obscura pilot weights",
    approximateRepoSizeMb: null,
    approximateModelSizeMb: 0.017,
    weightsFormat: "local ONNX · compact grid MLP",
    onnxCompatibility: "verified-local",
    transformersJsCompatibility: "not-verified",
    webGpuCompatibility: "verified-local",
    wasmCompatibility: "plausible",
    uiSuitability: "prototype-ui-match",
    availability: "sanity-installed",
    advantages: ["trained on bounded real web screenshots", "same browser worker and export contract", "keeps YOLOS and procedural probe available for comparison"],
    disadvantages: ["pilot has only 253 unique images", "grid MLP is capacity-limited", "not a final UI detector or quality claim"],
  },
  {
    id: "obscura-multibox-sanity",
    name: "Obscura Shared-Grid Multi-box Sanity Detector",
    task: "object-detection",
    sourceUrl: "local://training/multibox-sanity",
    license: "Obscura project prototype",
    approximateRepoSizeMb: null,
    approximateModelSizeMb: null,
    weightsFormat: "local ONNX · three slots per spatial cell",
    onnxCompatibility: "verified-local",
    transformersJsCompatibility: "not-verified",
    webGpuCompatibility: "verified-local",
    wasmCompatibility: "plausible",
    uiSuitability: "prototype-ui-match",
    availability: "sanity-installed",
    advantages: ["supports multiple predictions per spatial cell", "checked ONNX export", "uses the existing browser worker contract"],
    disadvantages: ["sanity artifact only", "shared pooled-RGB features are not a final detector", "not trained on the real ScreenParse pilot"],
  },
  {
    id: "yolox-nano-screenparse",
    name: "YOLOX-Nano ScreenParse sanity checkpoint",
    task: "object-detection",
    sourceUrl: "https://github.com/Megvii-BaseDetection/YOLOX",
    license: "Apache-2.0 upstream; Obscura checkpoint is an experiment artifact",
    approximateRepoSizeMb: null,
    approximateModelSizeMb: 3.76,
    weightsFormat: "local ONNX · 10-class ScreenParse sanity checkpoint",
    onnxCompatibility: "verified-local",
    transformersJsCompatibility: "not-verified",
    webGpuCompatibility: "verified-local",
    wasmCompatibility: "verified-local",
    uiSuitability: "general-detector",
    availability: "sanity-installed",
    advantages: ["898,509-parameter anchor-free multi-box detector", "checked local ONNX export", "preserves the existing worker/model-selection contract"],
    disadvantages: ["trained on only 32 real ScreenParse images", "held-out quality is currently low and overproduces boxes", "not a final UI detector or scale-up recommendation"],
  },
  {
    id: "yolov10n-onnx-community",
    name: "YOLOv10n (ONNX Community)",
    task: "object-detection",
    sourceUrl: "https://huggingface.co/onnx-community/yolov10n/tree/main",
    license: "AGPL-3.0",
    approximateRepoSizeMb: 40.9,
    approximateModelSizeMb: 40.9,
    weightsFormat: "ONNX",
    onnxCompatibility: "documented",
    transformersJsCompatibility: "documented",
    webGpuCompatibility: "plausible",
    wasmCompatibility: "plausible",
    uiSuitability: "general-detector",
    availability: "browser-compatible-unverified",
    advantages: ["documented Transformers.js object-detection usage", "spatial output", "small variant"],
    disadvantages: ["COCO/general-object orientation", "larger download", "AGPL-3.0 requires project license review", "not run in this build"],
  },
  {
    id: "gpa-gui-detector",
    name: "GPA-GUI-Detector",
    task: "object-detection",
    sourceUrl: "https://huggingface.co/Salesforce/GPA-GUI-Detector",
    license: "MIT",
    approximateRepoSizeMb: 43.5,
    approximateModelSizeMb: 40.6,
    weightsFormat: "Ultralytics PyTorch .pt",
    onnxCompatibility: "not-verified",
    transformersJsCompatibility: "not-verified",
    webGpuCompatibility: "not-verified",
    wasmCompatibility: "not-verified",
    uiSuitability: "strong-ui-match",
    availability: "native-only",
    advantages: ["trained for interactive UI elements and icons", "permissive MIT license"],
    disadvantages: ["native PyTorch/Ultralytics artifact", "no browser ONNX path documented", "not run in this build"],
  },
  {
    id: "screen-parser",
    name: "ScreenParser",
    task: "object-detection",
    sourceUrl: "https://huggingface.co/docling-project/ScreenParser",
    license: "Apache-2.0",
    approximateRepoSizeMb: 153,
    approximateModelSizeMb: null,
    weightsFormat: "Ultralytics YOLO11-L best.pt",
    onnxCompatibility: "not-verified",
    transformersJsCompatibility: "not-verified",
    webGpuCompatibility: "not-verified",
    wasmCompatibility: "not-verified",
    uiSuitability: "strong-ui-match",
    availability: "native-only",
    advantages: ["55 screen/UI classes including controls and text regions", "strongest semantic match in the survey", "Apache-2.0"],
    disadvantages: ["large YOLO11-L artifact", "native Ultralytics workflow", "not lightweight or browser-ready as published"],
  },
  {
    id: "web-form-ui-field-detection",
    name: "Web Form UI Field Detection",
    task: "object-detection",
    sourceUrl: "https://huggingface.co/foduucom/web-form-ui-field-detection/tree/main",
    license: null,
    approximateRepoSizeMb: 23.2,
    approximateModelSizeMb: null,
    weightsFormat: "Ultralytics PyTorch best.pt",
    onnxCompatibility: "not-verified",
    transformersJsCompatibility: "not-verified",
    webGpuCompatibility: "not-verified",
    wasmCompatibility: "not-verified",
    uiSuitability: "forms-only",
    availability: "native-only",
    advantages: ["web-form-oriented labels", "smaller than the screen parser"],
    disadvantages: ["no browser artifact verified", "license not stated on the model page", "limited beyond forms"],
  },
  {
    id: "uitag-yolo11s-ui-detect-v1",
    name: "UITag YOLO11s UI Detect v1",
    task: "object-detection",
    sourceUrl: "https://huggingface.co/laywens/uitag-yolo11s-ui-detect-v1",
    license: "MIT",
    approximateRepoSizeMb: null,
    approximateModelSizeMb: 18,
    weightsFormat: "gated Ultralytics PyTorch .pt",
    onnxCompatibility: "not-verified",
    transformersJsCompatibility: "not-verified",
    webGpuCompatibility: "not-verified",
    wasmCompatibility: "not-verified",
    uiSuitability: "strong-ui-match",
    availability: "gated-native-only",
    advantages: ["UI-specific nine-class detector", "MIT license", "smaller native weight than ScreenParser"],
    disadvantages: ["gated download", "desktop UI and tiling assumptions", "no browser ONNX path verified"],
  },
];

export function getVisionModelCandidate(id: string): VisionModelCandidate | undefined {
  return VISION_MODEL_CATALOG.find((candidate) => candidate.id === id);
}
