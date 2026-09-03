import type { BoundingBox } from "../shared/types";

export interface ImageBox {
  xmin: number;
  ymin: number;
  xmax: number;
  ymax: number;
}

export interface ImageSize {
  width: number;
  height: number;
}

export interface ViewportSize {
  width: number;
  height: number;
}

function finiteOrZero(value: number): number {
  return Number.isFinite(value) ? value : 0;
}

function round(value: number): number {
  return Math.round(value * 100) / 100;
}

/** Convert screenshot-pixel boxes to viewport CSS-pixel boxes. */
export function imageBoxToViewport(
  box: ImageBox,
  image: ImageSize,
  viewport: ViewportSize,
): BoundingBox {
  const scaleX = image.width > 0 ? viewport.width / image.width : 1;
  const scaleY = image.height > 0 ? viewport.height / image.height : 1;
  const left = Math.max(0, Math.min(viewport.width, finiteOrZero(box.xmin) * scaleX));
  const top = Math.max(0, Math.min(viewport.height, finiteOrZero(box.ymin) * scaleY));
  const right = Math.max(left, Math.min(viewport.width, finiteOrZero(box.xmax) * scaleX));
  const bottom = Math.max(top, Math.min(viewport.height, finiteOrZero(box.ymax) * scaleY));
  return {
    x: round(left),
    y: round(top),
    width: round(right - left),
    height: round(bottom - top),
  };
}
