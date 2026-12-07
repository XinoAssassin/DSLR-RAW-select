/**
 * A photo with an optional focus-peaking overlay and focus-crop reticle. The photo stays a native
 * <img> so the browser keeps colour-managing its Adobe RGB / sRGB ICC profile; the transparent
 * peaking <canvas> and the reticle share one box that is exactly the displayed image, so neither
 * drifts into the letterbox on portrait or panoramic frames.
 */
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import type { FocusCropBox } from "../api/types";
import {
  clearPeakingOverlay,
  renderPeakingOverlay,
  type PeakingConfig,
} from "../lib/focusPeaking";

export interface PeakingImageProps {
  src: string | null;
  alt: string;
  peaking: PeakingConfig;
  className?: string;
  imgClassName?: string;
  focusCropBox?: FocusCropBox | null;
  showFocusReticle?: boolean;
  emptyLabel?: string;
  loading?: "eager" | "lazy";
  onDoubleClick?: () => void;
}

interface Size {
  w: number;
  h: number;
}

function clampPct(v: number, hi = 100): number {
  if (!Number.isFinite(v)) return 0;
  return Math.min(hi, Math.max(0, v));
}

/** The focus crop's box as percentages of the displayed image; null when it has no usable size. */
function reticleStyle(box: FocusCropBox | null | undefined) {
  if (!box || !(box.src_w > 0) || !(box.src_h > 0)) return null;
  const left = clampPct(((box.cx - box.w / 2) / box.src_w) * 100);
  const top = clampPct(((box.cy - box.h / 2) / box.src_h) * 100);
  const width = clampPct((box.w / box.src_w) * 100, 100 - left);
  const height = clampPct((box.h / box.src_h) * 100, 100 - top);
  return { left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%` };
}

export function PeakingImage({
  src,
  alt,
  peaking,
  className,
  imgClassName,
  focusCropBox,
  showFocusReticle = false,
  emptyLabel,
  loading = "eager",
  onDoubleClick,
}: PeakingImageProps) {
  const frameRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  /** Load state is remembered per URL, so a new `src` starts unloaded without an effect. */
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const [natural, setNatural] = useState<Size | null>(null);
  const [frame, setFrame] = useState<Size | null>(null);

  const loaded = src !== null && loadedSrc === src;
  const failed = src !== null && failedSrc === src;

  const markLoaded = (img: HTMLImageElement) => {
    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
      setNatural({ w: img.naturalWidth, h: img.naturalHeight });
    }
    setLoadedSrc(src);
  };

  // an image served from the browser cache can be complete before its load event is handled
  useLayoutEffect(() => {
    const img = imgRef.current;
    if (src !== null && img && img.complete && img.naturalWidth > 0) {
      setNatural({ w: img.naturalWidth, h: img.naturalHeight });
      setLoadedSrc(src);
    }
  }, [src]);

  useLayoutEffect(() => {
    const el = frameRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      setFrame((cur) => (cur && cur.w === w && cur.h === h ? cur : { w, h }));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const { enabled, color, sensitivity, opacity } = peaking;
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const img = imgRef.current;
    if (enabled && loaded && img) {
      renderPeakingOverlay(img, canvas, { color, sensitivity, opacity });
    } else {
      clearPeakingOverlay(canvas);
    }
  }, [src, loaded, enabled, color, sensitivity, opacity]);

  // Once both sizes are known the shrink-wrap box gets the fitted size in pixels: a percentage
  // max-height does not resolve inside an auto-height wrapper, so CSS alone lets tall frames
  // overflow. The image is never upscaled, which keeps a 1:1 crop at 1:1.
  let fitted: { width: number; height: number } | null = null;
  if (loaded && natural && frame && frame.w > 0 && frame.h > 0) {
    const scale = Math.min(1, frame.w / natural.w, frame.h / natural.h);
    fitted = {
      width: Math.max(1, Math.floor(natural.w * scale)),
      height: Math.max(1, Math.floor(natural.h * scale)),
    };
  }

  const reticle = showFocusReticle ? reticleStyle(focusCropBox) : null;
  const showImage = src !== null && !failed;

  return (
    <div
      ref={frameRef}
      className={`relative flex h-full min-h-0 w-full min-w-0 items-center justify-center overflow-hidden ${className ?? ""}`}
      onDoubleClick={onDoubleClick}
    >
      {showImage ? (
        <>
          {!loaded && (
            <div
              data-testid="peaking-shimmer"
              aria-hidden="true"
              className="absolute inset-0 animate-pulse rounded-[2px] bg-surface/50"
            />
          )}
          <div
            className="relative inline-flex max-h-full max-w-full items-center justify-center"
            style={fitted ?? undefined}
          >
            <img
              key={src}
              ref={imgRef}
              src={src}
              alt={alt}
              loading={loading}
              decoding="async"
              draggable={false}
              onLoad={(e) => markLoaded(e.currentTarget)}
              onError={() => setFailedSrc(src)}
              className={`block rounded-[2px] object-contain transition-opacity duration-150 ${
                fitted ? "h-full w-full" : "h-auto max-h-full w-auto max-w-full"
              } ${loaded ? "opacity-100" : "opacity-0"} ${imgClassName ?? ""}`}
            />
            <canvas
              ref={canvasRef}
              aria-hidden="true"
              data-testid="peaking-canvas"
              className={`pointer-events-none absolute inset-0 h-full w-full ${enabled ? "" : "hidden"}`}
            />
            {reticle && (
              <div
                data-testid="focus-reticle"
                aria-hidden="true"
                className="pointer-events-none absolute border border-dashed border-active-ring/80"
                style={reticle}
              />
            )}
          </div>
        </>
      ) : (
        <div
          data-testid="peaking-empty"
          className="flex h-full w-full items-center justify-center rounded-[2px] border border-dashed border-hairline text-[11px] text-ink-muted"
        >
          {emptyLabel ?? "预览未缓存"}
        </div>
      )}
    </div>
  );
}

export interface PeakingControlsProps {
  peaking: PeakingConfig;
  setPeaking: (patch: Partial<PeakingConfig>) => void;
  togglePeaking: () => void;
}

const TOOL_BUTTON =
  "inline-flex h-6 items-center gap-1 rounded-[2px] border px-2 text-[11px] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";
const TOOL_ON = "border-hairline-strong bg-control-hover text-ink-primary";
const TOOL_OFF = "border-transparent text-ink-secondary hover:bg-control-hover hover:text-ink-primary";

export function toolButtonClass(on: boolean): string {
  return `${TOOL_BUTTON} ${on ? TOOL_ON : TOOL_OFF}`;
}

/** The peaking toggle with, while it is on, the red / cyan dots and the sensitivity slider. */
export function PeakingControls({ peaking, setPeaking, togglePeaking }: PeakingControlsProps) {
  return (
    <>
      <button
        type="button"
        aria-pressed={peaking.enabled}
        title="峰值对焦 (E)"
        onClick={togglePeaking}
        className={toolButtonClass(peaking.enabled)}
      >
        峰值对焦
        <span className="exif-mono text-ink-muted">E</span>
      </button>
      {peaking.enabled && (
        <>
          <button
            type="button"
            aria-label="峰值颜色：红"
            aria-pressed={peaking.color === "red"}
            title="徕卡红"
            onClick={() => setPeaking({ color: "red" })}
            className={`h-3 w-3 rounded-full bg-peaking-red focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring ${
              peaking.color === "red" ? "ring-1 ring-active-ring" : "opacity-50 hover:opacity-100"
            }`}
          />
          <button
            type="button"
            aria-label="峰值颜色：青"
            aria-pressed={peaking.color === "cyan"}
            title="光学青"
            onClick={() => setPeaking({ color: "cyan" })}
            className={`h-3 w-3 rounded-full bg-peaking-cyan focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring ${
              peaking.color === "cyan" ? "ring-1 ring-active-ring" : "opacity-50 hover:opacity-100"
            }`}
          />
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={peaking.sensitivity}
            aria-label="峰值灵敏度"
            title={`峰值灵敏度 ${peaking.sensitivity}`}
            onChange={(e) => setPeaking({ sensitivity: Number(e.target.value) })}
            className="h-1 w-20 cursor-pointer accent-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring"
          />
        </>
      )}
    </>
  );
}
