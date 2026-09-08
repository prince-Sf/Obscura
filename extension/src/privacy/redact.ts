import type { BoundingBox, LocalPiiRegion } from "../shared/types";

export interface RedactionResult {
  sanitizedDataUrl: string;
  redactedRegions: number;
  imageWidth: number;
  imageHeight: number;
}

function dataUrlToBlob(dataUrl: string): Blob {
  const match = /^data:(image\/(?:png|jpeg|jpg));base64,([A-Za-z0-9+/=\s]+)$/i.exec(dataUrl);
  if (!match) throw new Error("The captured screenshot format is not supported.");
  const binary = globalThis.atob(match[2]);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return new Blob([bytes], { type: match[1].toLowerCase() === "image/jpg" ? "image/jpeg" : match[1] });
}

export function scaleRedactionBox(
  box: BoundingBox,
  viewportWidth: number,
  viewportHeight: number,
  imageWidth: number,
  imageHeight: number,
) {
  const scaleX = imageWidth / Math.max(1, viewportWidth);
  const scaleY = imageHeight / Math.max(1, viewportHeight);
  const x = Math.max(0, Math.min(imageWidth, box.x * scaleX));
  const y = Math.max(0, Math.min(imageHeight, box.y * scaleY));
  const right = Math.max(x, Math.min(imageWidth, (box.x + box.width) * scaleX));
  const bottom = Math.max(y, Math.min(imageHeight, (box.y + box.height) * scaleY));
  return { x, y, width: right - x, height: bottom - y };
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("The sanitized screenshot could not be encoded."));
    reader.onload = () => {
      if (typeof reader.result !== "string") reject(new Error("The sanitized screenshot was invalid."));
      else resolve(reader.result);
    };
    reader.readAsDataURL(blob);
  });
}

/**
 * Redact a screenshot in the extension UI process. The source data URL is
 * never returned from this function and is only held for the duration of the
 * local image decode/draw operation.
 */
export async function redactScreenshot(
  sourceDataUrl: string,
  regions: LocalPiiRegion[],
  viewport: { width: number; height: number },
): Promise<RedactionResult> {
  const image = await createImageBitmap(dataUrlToBlob(sourceDataUrl));
  try {
    const canvas = document.createElement("canvas");
    canvas.width = image.width;
    canvas.height = image.height;
    const context = canvas.getContext("2d", { alpha: false });
    if (!context) throw new Error("The browser could not create a local redaction canvas.");
    context.drawImage(image, 0, 0);
    context.font = `${Math.max(11, Math.round(image.width / 120))}px ui-monospace, monospace`;
    context.textBaseline = "middle";
    for (const region of regions) {
      const box = scaleRedactionBox(region.bbox, viewport.width, viewport.height, image.width, image.height);
      if (box.width <= 0 || box.height <= 0) continue;
      context.fillStyle = "#171a18";
      context.fillRect(box.x, box.y, box.width, box.height);
      context.fillStyle = "#f1f0ea";
      context.fillText("[REDACTED]", box.x + 5, box.y + box.height / 2, Math.max(0, box.width - 10));
    }
    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((value) => (value ? resolve(value) : reject(new Error("The sanitized screenshot could not be created."))), "image/png");
    });
    return {
      sanitizedDataUrl: await blobToDataUrl(blob),
      redactedRegions: regions.length,
      imageWidth: image.width,
      imageHeight: image.height,
    };
  } finally {
    image.close();
  }
}
