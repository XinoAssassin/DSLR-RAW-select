/**
 * Focus peaking as a transparent overlay. The photo itself stays a native <img>, so the browser
 * keeps colour-managing its embedded Adobe RGB / sRGB ICC profile; only the edge highlights are
 * drawn, on a <canvas> stacked above it. The canvas reads the image through an sRGB-ish 2D
 * context, which is fine for edge detection and never touches what the user judges colour on.
 */

export type PeakingColor = "red" | "cyan";

export interface PeakingConfig {
  enabled: boolean;
  color: PeakingColor;
  /** 0..100; higher marks softer edges too. */
  sensitivity: number;
  /** 0..1 peak alpha of the highlights. */
  opacity?: number;
}

export interface PeakingOptions {
  color: PeakingColor;
  sensitivity: number;
  opacity?: number;
}

export const PeakingColorRgb: Readonly<Record<PeakingColor, readonly [number, number, number]>> = {
  red: [255, 42, 60], // Leica red #ff2a3c
  cyan: [0, 229, 255], // optical cyan #00e5ff
};

export const DEFAULT_PEAKING_OPACITY = 0.92;
export const DEFAULT_PEAKING_MAX_DIMENSION = 1024;

/** The weakest highlighted pixel gets this share of the peak alpha; the rest ramps in. */
const MIN_ALPHA_SHARE = 0.4;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/**
 * Sobel magnitude (|gx| + |gy| on 0..255 luma, so 0..2040) an edge needs to be highlighted.
 * A gentle quadratic through 0 -> 240, 55 -> 115, 100 -> 36: the default 55 marks crisp
 * detail only, the top of the range also catches fine texture.
 */
export function sensitivityToThreshold(sensitivity: number): number {
  const s = Number.isFinite(sensitivity) ? clamp(sensitivity, 0, 100) : 55;
  const x = s / 100;
  return Math.round(240 - 255.72 * x + 51.72 * x * x);
}

function createImageData(width: number, height: number): ImageData {
  if (typeof ImageData !== "undefined") return new ImageData(width, height);
  // jsdom and workers without ImageData: the same shape, enough for the pure algorithm
  return {
    width,
    height,
    data: new Uint8ClampedArray(width * height * 4),
    colorSpace: "srgb",
  } as ImageData;
}

/**
 * The peaking mask of `src`: a 3x3 Sobel over integer Rec.601 luma; pixels whose |gx| + |gy|
 * reaches the threshold are painted in the peaking colour, with alpha rising smoothly from
 * MIN_ALPHA_SHARE of the peak at the threshold to the full peak at twice the threshold.
 * Everything else, including the one-pixel border, is fully transparent.
 */
export function computeFocusPeakingMask(src: ImageData, opts: PeakingOptions): ImageData {
  const { width: w, height: h, data } = src;
  const out = createImageData(Math.max(0, w), Math.max(0, h));
  if (w < 3 || h < 3) return out;

  const luma = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < luma.length; i += 1, p += 4) {
    luma[i] = (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) >> 8;
  }

  const threshold = sensitivityToThreshold(opts.sensitivity);
  const [r, g, b] = PeakingColorRgb[opts.color] ?? PeakingColorRgb.red;
  const peak = 255 * clamp(opts.opacity ?? DEFAULT_PEAKING_OPACITY, 0, 1);
  const base = peak * MIN_ALPHA_SHARE;
  const ramp = peak - base;
  const span = Math.max(1, threshold);
  const o = out.data;

  for (let y = 1; y < h - 1; y += 1) {
    let i = y * w + 1;
    for (let x = 1; x < w - 1; x += 1, i += 1) {
      const tl = luma[i - w - 1];
      const tc = luma[i - w];
      const tr = luma[i - w + 1];
      const ml = luma[i - 1];
      const mr = luma[i + 1];
      const bl = luma[i + w - 1];
      const bc = luma[i + w];
      const br = luma[i + w + 1];
      const gx = tr + 2 * mr + br - tl - 2 * ml - bl;
      const gy = bl + 2 * bc + br - tl - 2 * tc - tr;
      const mag = (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);
      if (mag < threshold) continue;
      const excess = (mag - threshold) / span;
      const p = i * 4;
      o[p] = r;
      o[p + 1] = g;
      o[p + 2] = b;
      o[p + 3] = Math.max(1, Math.round(base + ramp * (excess >= 1 ? 1 : excess)));
    }
  }
  return out;
}

export interface RenderPeakingOptions extends PeakingOptions {
  /** Long side of the analysed image; the overlay is stretched back over the photo by CSS. */
  maxDimension?: number;
}

let scratch: HTMLCanvasElement | null = null;
let scratchCtx: CanvasRenderingContext2D | null = null;

function scratchContext(): CanvasRenderingContext2D | null {
  if (typeof document === "undefined") return null;
  if (!scratch) {
    scratch = document.createElement("canvas");
    scratchCtx = scratch.getContext("2d", { willReadFrequently: true });
  }
  return scratchCtx;
}

/** Scratch size: the image's natural size, its long side capped at maxDimension. */
export function peakingScratchSize(
  naturalWidth: number,
  naturalHeight: number,
  maxDimension = DEFAULT_PEAKING_MAX_DIMENSION,
): { width: number; height: number } {
  const long = Math.max(naturalWidth, naturalHeight);
  const scale = long > maxDimension ? maxDimension / long : 1;
  return {
    width: Math.max(1, Math.round(naturalWidth * scale)),
    height: Math.max(1, Math.round(naturalHeight * scale)),
  };
}

/**
 * Paint the peaking mask of a loaded <img> onto `overlayCanvas`. The canvas gets the scratch
 * resolution as its bitmap size; position and size it over the image with CSS. Returns false,
 * leaving the canvas cleared, when the image is not decoded yet, is broken, or is
 * cross-origin tainted.
 */
export function renderPeakingOverlay(
  img: HTMLImageElement,
  overlayCanvas: HTMLCanvasElement,
  opts: RenderPeakingOptions,
): boolean {
  const nw = img.naturalWidth;
  const nh = img.naturalHeight;
  if (!img.complete || !nw || !nh) {
    clearPeakingOverlay(overlayCanvas);
    return false;
  }
  const ctx = scratchContext();
  const out = overlayCanvas.getContext("2d");
  if (!ctx || !out || !scratch) return false;

  const { width, height } = peakingScratchSize(nw, nh, opts.maxDimension);
  let frame: ImageData;
  try {
    if (scratch.width !== width || scratch.height !== height) {
      scratch.width = width;
      scratch.height = height;
    } else {
      ctx.clearRect(0, 0, width, height);
    }
    ctx.drawImage(img, 0, 0, width, height);
    frame = ctx.getImageData(0, 0, width, height);
  } catch {
    clearPeakingOverlay(overlayCanvas);
    return false;
  }

  const mask = computeFocusPeakingMask(frame, opts);
  if (overlayCanvas.width !== width || overlayCanvas.height !== height) {
    overlayCanvas.width = width;
    overlayCanvas.height = height;
  }
  out.putImageData(mask, 0, 0);
  return true;
}

export function clearPeakingOverlay(overlayCanvas: HTMLCanvasElement): void {
  const ctx = overlayCanvas.getContext("2d");
  ctx?.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}
