import type { BoundingBox, ScreenElement, VisualDetection } from "../shared/types";

export interface BenchmarkGroundTruth {
  id: string;
  label: string;
  bbox: BoundingBox;
}

export interface BenchmarkDetection {
  id: string;
  label: string;
  bbox: BoundingBox;
  confidence: number;
}

export interface ClassMetrics {
  label: string;
  truePositive: number;
  falsePositive: number;
  falseNegative: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface BenchmarkMetrics {
  iouThreshold: number;
  truePositive: number;
  falsePositive: number;
  falseNegative: number;
  precision: number;
  recall: number;
  f1: number;
  meanIoU: number;
  averageConfidence: number;
  detectionCount: number;
  matchedCount: number;
  perClass: ClassMetrics[];
}

export interface DomVisionOverlap {
  domElementId: string;
  visualDetectionId: string;
  iou: number;
}

export interface DomVisionComparison {
  domCount: number;
  visualCount: number;
  overlaps: DomVisionOverlap[];
  domOnlyIds: string[];
  visualOnlyIds: string[];
}

function ratio(numerator: number, denominator: number): number {
  return denominator > 0 ? numerator / denominator : 0;
}

function f1Score(precision: number, recall: number): number {
  return precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
}

/** Normalize model/annotation naming without changing the source labels. */
export function normalizeBenchmarkLabel(label: string): string {
  const normalized = label.trim().toLowerCase().replace(/[\s_]+/g, "-");
  const aliases: Record<string, string> = {
    "text-input": "input",
    textbox: "input",
    email: "input",
    telephone: "input",
    tel: "input",
    password: "password-field",
    "password-input": "password-field",
    radiobox: "radio",
    checkbox: "checkbox",
    selectbox: "select",
  };
  return aliases[normalized] ?? normalized;
}

/** Intersection-over-union for viewport-relative CSS-pixel boxes. */
export function intersectionOverUnion(first: BoundingBox, second: BoundingBox): number {
  const left = Math.max(first.x, second.x);
  const top = Math.max(first.y, second.y);
  const right = Math.min(first.x + first.width, second.x + second.width);
  const bottom = Math.min(first.y + first.height, second.y + second.height);
  const intersectionWidth = Math.max(0, right - left);
  const intersectionHeight = Math.max(0, bottom - top);
  const intersection = intersectionWidth * intersectionHeight;
  const firstArea = Math.max(0, first.width) * Math.max(0, first.height);
  const secondArea = Math.max(0, second.width) * Math.max(0, second.height);
  const union = firstArea + secondArea - intersection;
  return union > 0 ? intersection / union : 0;
}

function toClassMetrics(
  label: string,
  truePositive: number,
  falsePositive: number,
  falseNegative: number,
): ClassMetrics {
  const precision = ratio(truePositive, truePositive + falsePositive);
  const recall = ratio(truePositive, truePositive + falseNegative);
  return {
    label,
    truePositive,
    falsePositive,
    falseNegative,
    precision,
    recall,
    f1: f1Score(precision, recall),
  };
}

/** Evaluate one model output against selector-resolved ground truth boxes. */
export function evaluateDetections(
  groundTruth: BenchmarkGroundTruth[],
  detections: BenchmarkDetection[] | VisualDetection[],
  iouThreshold = 0.5,
): BenchmarkMetrics {
  const safeThreshold = Number.isFinite(iouThreshold)
    ? Math.max(0, Math.min(1, iouThreshold))
    : 0.5;
  const remainingGroundTruth = groundTruth.map((item, index) => ({ item, index, matched: false }));
  const orderedDetections = [...detections]
    .map((detection, index) => ({ detection, index }))
    .sort((first, second) => second.detection.confidence - first.detection.confidence);
  const matchedIoUs: number[] = [];
  const truePositiveByClass = new Map<string, number>();
  const falsePositiveByClass = new Map<string, number>();
  const falseNegativeByClass = new Map<string, number>();

  for (const { detection } of orderedDetections) {
    const label = normalizeBenchmarkLabel(
      detection.label || ("type" in detection ? detection.type : "object"),
    );
    let bestMatch: (typeof remainingGroundTruth)[number] | undefined;
    let bestIoU = 0;
    for (const candidate of remainingGroundTruth) {
      if (candidate.matched || normalizeBenchmarkLabel(candidate.item.label) !== label) continue;
      const candidateIoU = intersectionOverUnion(detection.bbox, candidate.item.bbox);
      if (candidateIoU > bestIoU) {
        bestIoU = candidateIoU;
        bestMatch = candidate;
      }
    }
    if (bestMatch && bestIoU >= safeThreshold) {
      bestMatch.matched = true;
      matchedIoUs.push(bestIoU);
      truePositiveByClass.set(label, (truePositiveByClass.get(label) ?? 0) + 1);
    } else {
      falsePositiveByClass.set(label, (falsePositiveByClass.get(label) ?? 0) + 1);
    }
  }

  for (const candidate of remainingGroundTruth) {
    if (candidate.matched) continue;
    const label = normalizeBenchmarkLabel(candidate.item.label);
    falseNegativeByClass.set(label, (falseNegativeByClass.get(label) ?? 0) + 1);
  }

  const labels = new Set([
    ...truePositiveByClass.keys(),
    ...falsePositiveByClass.keys(),
    ...falseNegativeByClass.keys(),
  ]);
  const perClass = [...labels].sort().map((label) =>
    toClassMetrics(
      label,
      truePositiveByClass.get(label) ?? 0,
      falsePositiveByClass.get(label) ?? 0,
      falseNegativeByClass.get(label) ?? 0,
    ),
  );
  const truePositive = matchedIoUs.length;
  const falsePositive = orderedDetections.length - truePositive;
  const falseNegative = remainingGroundTruth.length - truePositive;
  const precision = ratio(truePositive, truePositive + falsePositive);
  const recall = ratio(truePositive, truePositive + falseNegative);
  const confidenceTotal = orderedDetections.reduce(
    (total, { detection }) => total + Math.max(0, Math.min(1, Number(detection.confidence) || 0)),
    0,
  );
  return {
    iouThreshold: safeThreshold,
    truePositive,
    falsePositive,
    falseNegative,
    precision,
    recall,
    f1: f1Score(precision, recall),
    meanIoU: ratio(matchedIoUs.reduce((total, iou) => total + iou, 0), matchedIoUs.length),
    averageConfidence: ratio(confidenceTotal, orderedDetections.length),
    detectionCount: orderedDetections.length,
    matchedCount: truePositive,
    perClass,
  };
}

/** Compare spatial agreement without collapsing the independent DOM/vision sources. */
export function compareDomAndVision(
  domElements: Array<Pick<ScreenElement, "id" | "bbox">>,
  visualDetections: Array<Pick<VisualDetection, "id" | "bbox">>,
  iouThreshold = 0.5,
): DomVisionComparison {
  const overlaps: DomVisionOverlap[] = [];
  const matchedDom = new Set<string>();
  const matchedVisual = new Set<string>();
  for (const domElement of domElements) {
    for (const visualDetection of visualDetections) {
      const iou = intersectionOverUnion(domElement.bbox, visualDetection.bbox);
      if (iou < iouThreshold) continue;
      overlaps.push({
        domElementId: domElement.id,
        visualDetectionId: visualDetection.id,
        iou,
      });
      matchedDom.add(domElement.id);
      matchedVisual.add(visualDetection.id);
    }
  }
  return {
    domCount: domElements.length,
    visualCount: visualDetections.length,
    overlaps,
    domOnlyIds: domElements.filter((element) => !matchedDom.has(element.id)).map((element) => element.id),
    visualOnlyIds: visualDetections
      .filter((detection) => !matchedVisual.has(detection.id))
      .map((detection) => detection.id),
  };
}
