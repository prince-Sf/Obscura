import type {
  PerceptionResult,
  ScreenContext,
  ScreenDetection,
  VisualDetection,
  VisualPerceptionInfo,
} from "../shared/types";

/** Keep DOM and visual sources separate so OCR can join this boundary later. */
export function createPerceptionResult(
  domDetections: ScreenDetection[],
  visualDetections: VisualDetection[],
): PerceptionResult {
  return {
    domDetections: [...domDetections],
    visualDetections: [...visualDetections],
  };
}

/** Add derived visual metadata to the existing context without adding pixels. */
export function mergeVisualPerception(
  context: ScreenContext,
  visualDetections: VisualDetection[],
  visualPerception: VisualPerceptionInfo,
): ScreenContext {
  const perceptionResult = createPerceptionResult(context.detections, visualDetections);
  return {
    ...context,
    schemaVersion: "1.1",
    visualDetections: [...perceptionResult.visualDetections],
    visualPerception,
    privacy: {
      ...context.privacy,
      captureScope: "visible-viewport-dom-and-screen",
      rawScreenshotIncluded: false,
      rawScreenshotPersisted: false,
      visualContextTransmissionAllowed: false,
    },
  };
}
