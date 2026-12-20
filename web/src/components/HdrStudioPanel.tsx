/**
 * The HDR Studio of the loupe: a non-destructive single-RAW HDR recipe per photo, rendered by the
 * server to an Ultra HDR Gain Map JPEG. `useHdrStudio` owns the recipe and the live preview,
 * `HdrStage` shows it, `HdrStudioPanel` is the docked panel of presets, sliders and exports.
 *
 * The preview stays a native <img> on an object URL: only the browser's own decoder applies the
 * ISO 21496-1 gain map on an HDR display, so the photo never passes through a 2D canvas.
 */
import { Download, FolderOutput, RotateCcw, Save, X } from "lucide-react";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from "react";

import * as api from "../api/client";
import {
  DEFAULT_HDR_RECIPE,
  type HdrPreviewMeta,
  type HdrRecipe,
  type HdrRecipeParam,
  type HdrRecipeResponse,
  type PhotoView,
} from "../api/types";
import { errorText, useDarkroom } from "../state/useDarkroomStore";

// ---------------------------------------------------------------------------
// constants
// ---------------------------------------------------------------------------

export const HDR_PREVIEW_DEBOUNCE_MS = 120;
/** The long side asked of the preview render; the server caps it at the same value. */
export const HDR_PREVIEW_LONG_SIDE = 1600;

export const HDR_PRESETS: readonly { key: string; label: string }[] = [
  { key: "natural", label: "自然 HDR" },
  { key: "vivid_daylight", label: "日光通透" },
  { key: "night_neon", label: "夜景霓虹" },
];

export interface HdrSliderSpec {
  key: HdrRecipeParam;
  label: string;
  min: number;
  max: number;
  step: number;
  digits: number;
  /** False for a value that is never negative: no "+" in the readout. */
  signed: boolean;
}

export const HDR_SLIDERS: readonly HdrSliderSpec[] = [
  { key: "exposure_ev", label: "曝光 (EV)", min: -3, max: 3, step: 0.05, digits: 2, signed: true },
  { key: "hdr_headroom_ev", label: "HDR 亮度上限 (EV)", min: 0.5, max: 4, step: 0.1, digits: 1, signed: false },
  { key: "highlights", label: "高光", min: -1, max: 1, step: 0.02, digits: 2, signed: true },
  { key: "shadows", label: "阴影", min: -1, max: 1, step: 0.02, digits: 2, signed: true },
  { key: "contrast", label: "对比度", min: -0.5, max: 0.5, step: 0.02, digits: 2, signed: true },
  { key: "saturation", label: "饱和度", min: -0.5, max: 0.5, step: 0.02, digits: 2, signed: true },
  { key: "wb_temp", label: "色温微调", min: -1, max: 1, step: 0.02, digits: 2, signed: true },
  { key: "wb_tint", label: "色调微调", min: -1, max: 1, step: 0.02, digits: 2, signed: true },
];

const HDR_DISPLAY_QUERY = "(dynamic-range: high)";

// ---------------------------------------------------------------------------
// pure helpers
// ---------------------------------------------------------------------------

export function formatHdrValue(v: number, spec: Pick<HdrSliderSpec, "digits" | "signed">): string {
  const text = v.toFixed(spec.digits);
  // "-0.00" reads as an edit that is not there
  const zero = Number(text) === 0;
  if (zero) return (0).toFixed(spec.digits);
  return spec.signed && v > 0 ? `+${text}` : text;
}

export function hdrRecipesEqual(a: HdrRecipe, b: HdrRecipe): boolean {
  if ((a.preset ?? null) !== (b.preset ?? null)) return false;
  return HDR_SLIDERS.every(({ key }) => Math.abs(a[key] - b[key]) < 1e-6);
}

/** A full recipe from whatever the server sent: a missing or non-numeric field takes the default. */
function completeRecipe(r: Partial<HdrRecipe> | null | undefined): HdrRecipe {
  const out: HdrRecipe = { ...DEFAULT_HDR_RECIPE };
  if (!r) return out;
  for (const { key } of HDR_SLIDERS) {
    const v = r[key];
    if (typeof v === "number" && Number.isFinite(v)) out[key] = v;
  }
  out.preset = typeof r.preset === "string" && r.preset ? r.preset : null;
  return out;
}

function clampPct(v: number): number {
  if (!Number.isFinite(v)) return 50;
  return Math.min(100, Math.max(0, v));
}

/** Starts a browser download without leaving the page. */
function triggerDownload(url: string): void {
  const a = document.createElement("a");
  a.href = url;
  a.download = "";
  a.rel = "noopener";
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
}

// ---------------------------------------------------------------------------
// display capability
// ---------------------------------------------------------------------------

/** True while the screen the window is on can show HDR headroom; follows a move between screens. */
export function useHdrDisplay(): boolean {
  const [hdr, setHdr] = useState(
    () =>
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia(HDR_DISPLAY_QUERY).matches,
  );

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mql = window.matchMedia(HDR_DISPLAY_QUERY);
    const onChange = (e: MediaQueryListEvent) => setHdr(e.matches);
    setHdr(mql.matches);
    if (typeof mql.addEventListener !== "function") return;
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, []);

  return hdr;
}

// ---------------------------------------------------------------------------
// the studio state
// ---------------------------------------------------------------------------

export interface HdrPreviewState {
  photoId: number;
  /** An object URL of the Gain Map JPEG; the studio revokes it. */
  url: string;
  meta: HdrPreviewMeta;
}

export interface HdrStudio {
  photoId: number | null;
  /** True once the photo's recipe (or, after a failed load, the default) is in the sliders. */
  ready: boolean;
  recipe: HdrRecipe;
  /** The server's last answer for this photo; null before it arrived or when it failed. */
  server: HdrRecipeResponse | null;
  recipeError: string | null;
  /** The latest render of this photo; null until the first one arrived. */
  preview: HdrPreviewState | null;
  rendering: boolean;
  previewError: string | null;
  /** The sliders differ from what the server holds. */
  dirty: boolean;
  /** A save, reset or export is in flight. */
  busy: boolean;
  setParam: (key: HdrRecipeParam, value: number) => void;
  resetParam: (key: HdrRecipeParam) => void;
  applyPreset: (key: string) => void;
  save: () => Promise<boolean>;
  reset: () => Promise<void>;
  download: () => Promise<void>;
  exportToNas: () => Promise<void>;
}

interface Session {
  photoId: number;
  server: HdrRecipeResponse | null;
  error: string | null;
  recipe: HdrRecipe;
}

/**
 * The recipe and live preview of one photo; `photo` is null while the studio is closed. A new
 * photo aborts whatever the previous one still had in flight and frees its preview.
 */
export function useHdrStudio(photo: PhotoView | null): HdrStudio {
  const { pushToast } = useDarkroom();
  const photoId = photo?.id ?? null;

  const [session, setSession] = useState<Session | null>(null);
  const [preview, setPreview] = useState<HdrPreviewState | null>(null);
  const [rendering, setRendering] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const current = session !== null && session.photoId === photoId ? session : null;
  const ready = current !== null;
  const recipe = current?.recipe ?? DEFAULT_HDR_RECIPE;
  const server = current?.server ?? null;

  // -- recipe ---------------------------------------------------------------------------
  useEffect(() => {
    if (photoId === null) return;
    const ctrl = new AbortController();
    api.getHdrRecipe(photoId, { signal: ctrl.signal }).then(
      (res) => {
        if (ctrl.signal.aborted) return;
        setSession({ photoId, server: res, error: null, recipe: completeRecipe(res.recipe) });
      },
      (e: unknown) => {
        if (ctrl.signal.aborted) return;
        // the sliders still work on the default recipe; the panel shows what went wrong
        setSession({ photoId, server: null, error: errorText(e), recipe: { ...DEFAULT_HDR_RECIPE } });
      },
    );
    return () => {
      ctrl.abort();
      setSession(null);
    };
  }, [photoId]);

  // -- preview ----------------------------------------------------------------------------
  const urlRef = useRef<string | null>(null);
  /** Shows `next` and frees the object URL it replaces. */
  const swapPreview = useCallback((next: HdrPreviewState | null) => {
    const old = urlRef.current;
    urlRef.current = next?.url ?? null;
    setPreview(next);
    if (old !== null) URL.revokeObjectURL(old);
  }, []);

  // another photo, a closed studio or an unmount: the preview goes, with its object URL
  useEffect(() => {
    return () => {
      swapPreview(null);
      setPreviewError(null);
      setRendering(false);
    };
  }, [photoId, swapPreview]);

  /** The photo whose first render was started: every later one is debounced. */
  const renderedFor = useRef<number | null>(null);
  useEffect(() => {
    if (photoId === null || !ready) return;
    const ctrl = new AbortController();
    const delay = renderedFor.current === photoId ? HDR_PREVIEW_DEBOUNCE_MS : 0;
    const timer = setTimeout(() => {
      renderedFor.current = photoId;
      setRendering(true);
      api
        .renderHdrPreview(photoId, { ...recipe, max_long_side: HDR_PREVIEW_LONG_SIDE }, { signal: ctrl.signal })
        .then(
          (res) => {
            if (ctrl.signal.aborted) return;
            swapPreview({ photoId, url: URL.createObjectURL(res.blob), meta: res.meta });
            setPreviewError(null);
            setRendering(false);
          },
          (e: unknown) => {
            if (ctrl.signal.aborted) return;
            setPreviewError(errorText(e));
            setRendering(false);
          },
        );
    }, delay);
    // a newer recipe cancels both the wait and the render it would have superseded
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [photoId, ready, recipe, swapPreview]);

  useEffect(() => {
    if (photoId === null) renderedFor.current = null;
  }, [photoId]);

  // -- edits ------------------------------------------------------------------------------
  const editRecipe = useCallback(
    (edit: (r: HdrRecipe) => HdrRecipe) => {
      setSession((cur) => {
        if (!cur || cur.photoId !== photoId) return cur;
        const next = edit(cur.recipe);
        return hdrRecipesEqual(next, cur.recipe) ? cur : { ...cur, recipe: next };
      });
    },
    [photoId],
  );

  const setParam = useCallback(
    (key: HdrRecipeParam, value: number) => {
      if (!Number.isFinite(value)) return;
      // a hand-moved slider is no longer the preset
      editRecipe((r) => (r[key] === value ? r : { ...r, [key]: value, preset: null }));
    },
    [editRecipe],
  );

  const resetParam = useCallback(
    (key: HdrRecipeParam) => setParam(key, DEFAULT_HDR_RECIPE[key]),
    [setParam],
  );

  const applyPreset = useCallback(
    (key: string) => {
      const preset = server?.presets?.[key];
      if (!preset) return;
      editRecipe(() => ({ ...completeRecipe(preset), preset: key }));
    },
    [server, editRecipe],
  );

  // -- actions ----------------------------------------------------------------------------
  const baseline = server ? completeRecipe(server.recipe) : DEFAULT_HDR_RECIPE;
  const dirty = ready && !hdrRecipesEqual(recipe, baseline);

  /** Takes the server's answer; the sliders follow it unless they moved while it was on its way. */
  const adopt = (id: number, res: HdrRecipeResponse, sent: HdrRecipe | null) => {
    setSession((cur) => {
      if (!cur || cur.photoId !== id) return cur;
      const untouched = sent === null || cur.recipe === sent;
      return { ...cur, server: res, error: null, recipe: untouched ? completeRecipe(res.recipe) : cur.recipe };
    });
  };

  const persist = async (): Promise<boolean> => {
    if (photoId === null || !ready) return false;
    const sent = recipe;
    try {
      adopt(photoId, await api.saveHdrRecipe(photoId, sent), sent);
      pushToast({ kind: "success", text: "已保存 HDR 配方" });
      return true;
    } catch (e) {
      pushToast({ kind: "error", text: "保存 HDR 配方失败", detail: errorText(e) });
      return false;
    }
  };

  const runBusy = async <T,>(fn: () => Promise<T>): Promise<T> => {
    setBusy(true);
    try {
      return await fn();
    } finally {
      setBusy(false);
    }
  };

  const save = () => runBusy(persist);

  const reset = () =>
    runBusy(async () => {
      if (photoId === null || !ready) return;
      if (!server?.saved) {
        editRecipe(() => ({ ...baseline }));
        pushToast({ kind: "info", text: "已恢复默认 HDR 参数" });
        return;
      }
      try {
        adopt(photoId, await api.deleteHdrRecipe(photoId), null);
        pushToast({ kind: "success", text: "已重置 HDR 配方" });
      } catch (e) {
        pushToast({ kind: "error", text: "重置 HDR 配方失败", detail: errorText(e) });
      }
    });

  // both exports render the saved recipe: unsaved edits are saved first so the file matches the sliders
  const download = () =>
    runBusy(async () => {
      if (photoId === null || !ready) return;
      if (dirty && !(await persist())) return;
      triggerDownload(api.photoHdrDownloadUrl(photoId));
      pushToast({ kind: "info", text: "开始下载全尺寸 Ultra HDR", detail: "全尺寸渲染需要几秒" });
    });

  const exportToNas = () =>
    runBusy(async () => {
      if (photoId === null || !ready) return;
      if (dirty && !(await persist())) return;
      try {
        const res = await api.startHdrExportJob({ photo_ids: [photoId] });
        pushToast({
          kind: "success",
          text: "已排队：导出到 NAS 目录",
          detail: `${res.photo_count} 张 · 任务 ${res.job_id.slice(0, 8)}`,
        });
      } catch (e) {
        pushToast({ kind: "error", text: "提交 HDR 导出失败", detail: errorText(e) });
      }
    });

  return {
    photoId,
    ready,
    recipe,
    server,
    recipeError: current?.error ?? null,
    preview: preview !== null && preview.photoId === photoId ? preview : null,
    rendering,
    previewError,
    dirty,
    busy,
    setParam,
    resetParam,
    applyPreset,
    save,
    reset,
    download,
    exportToNas,
  };
}

// ---------------------------------------------------------------------------
// the stage
// ---------------------------------------------------------------------------

interface Size {
  w: number;
  h: number;
}

export interface HdrStageProps {
  photo: PhotoView;
  studio: HdrStudio;
  /** The SDR / HDR split compare. */
  split: boolean;
  /** Where the divider stands, 0..100 % from the left. */
  splitPct: number;
  onSplitPctChange: (pct: number) => void;
}

const STAGE_LABEL =
  "pointer-events-none absolute top-2 exif-mono rounded-[2px] border border-hairline bg-panel/90 px-1.5 text-[11px] leading-5 text-ink-secondary";
const SDR_LIMIT_STYLE = { dynamicRangeLimit: "standard" } as CSSProperties;

/**
 * The HDR preview on the loupe stage. Until the first render arrives the photo's ICC preview
 * stands in, in the same <img> and at the size the render will have, so nothing flashes or jumps.
 */
export function HdrStage({ photo, studio, split, splitPct, onSplitPctChange }: HdrStageProps) {
  const frameRef = useRef<HTMLDivElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const [frame, setFrame] = useState<Size | null>(null);
  const [natural, setNatural] = useState<(Size & { src: string }) | null>(null);
  const dragging = useRef(false);

  const hdrUrl = studio.preview?.url ?? null;
  const iccUrl = photo.preview_orig_key ? api.photoPreviewUrl(photo.id, photo.preview_orig_key) : null;
  const src = hdrUrl ?? iccUrl;
  const showSplit = split && hdrUrl !== null;
  const pct = clampPct(splitPct);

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

  // Never upscaled. The stand-in ICC preview is also held to the render's long side, so the frame
  // keeps its size when the render replaces it.
  let fitted: { width: number; height: number } | null = null;
  if (natural && frame && frame.w > 0 && frame.h > 0) {
    const cap = natural.src === hdrUrl ? 1 : HDR_PREVIEW_LONG_SIDE / Math.max(natural.w, natural.h);
    const scale = Math.min(1, cap, frame.w / natural.w, frame.h / natural.h);
    fitted = {
      width: Math.max(1, Math.floor(natural.w * scale)),
      height: Math.max(1, Math.floor(natural.h * scale)),
    };
  }

  const moveDivider = (e: ReactPointerEvent<HTMLDivElement>) => {
    const rect = boxRef.current?.getBoundingClientRect();
    if (!rect || !(rect.width > 0)) return;
    onSplitPctChange(clampPct(((e.clientX - rect.left) / rect.width) * 100));
  };

  if (src === null) {
    return (
      <div
        ref={frameRef}
        data-testid="hdr-stage-empty"
        className="flex h-full w-full items-center justify-center rounded-[2px] border border-dashed border-hairline text-[11px] text-ink-muted"
      >
        {studio.previewError ? "HDR 预览不可用" : "预览未缓存，正在渲染 HDR…"}
      </div>
    );
  }

  return (
    <div
      ref={frameRef}
      className="relative flex h-full min-h-0 w-full min-w-0 items-center justify-center overflow-hidden"
    >
      <div
        // a new photo starts from a fresh <img>: the previous frame must not linger under its name
        key={photo.id}
        ref={boxRef}
        className="relative inline-flex max-h-full max-w-full items-center justify-center"
        style={fitted ?? undefined}
      >
        <img
          src={src}
          alt={photo.stem}
          decoding="async"
          draggable={false}
          data-testid="hdr-stage-image"
          data-hdr={hdrUrl !== null ? "true" : "false"}
          onLoad={(e) => {
            const img = e.currentTarget;
            if (img.naturalWidth > 0 && img.naturalHeight > 0) {
              setNatural({ src, w: img.naturalWidth, h: img.naturalHeight });
            }
          }}
          className={`block rounded-[2px] object-contain ${
            fitted ? "h-full w-full" : "h-auto max-h-full w-auto max-w-full"
          }`}
        />

        {showSplit && (
          <>
            {/* the same Gain Map JPEG, held to its SDR base rendition and clipped to the left part */}
            <img
              src={hdrUrl}
              alt={`${photo.stem} SDR 回退`}
              decoding="async"
              draggable={false}
              data-testid="hdr-split-sdr"
              data-dynamic-range-limit="standard"
              className="pointer-events-none absolute inset-0 block h-full w-full rounded-[2px] object-contain"
              style={{ ...SDR_LIMIT_STYLE, clipPath: `inset(0 ${100 - pct}% 0 0)` }}
            />
            <span className={`${STAGE_LABEL} left-2`}>SDR 回退</span>
            <span className={`${STAGE_LABEL} right-2`}>HDR Gain Map</span>
            <div
              role="separator"
              aria-orientation="vertical"
              aria-label="SDR / HDR 分界线"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(pct)}
              data-testid="hdr-split-divider"
              className="absolute inset-y-0 z-10 w-4 -translate-x-1/2 cursor-ew-resize touch-none"
              style={{ left: `${pct}%` }}
              onPointerDown={(e) => {
                dragging.current = true;
                e.currentTarget.setPointerCapture?.(e.pointerId);
                moveDivider(e);
              }}
              onPointerMove={(e) => {
                if (dragging.current) moveDivider(e);
              }}
              onPointerUp={(e) => {
                dragging.current = false;
                e.currentTarget.releasePointerCapture?.(e.pointerId);
              }}
              onPointerCancel={() => {
                dragging.current = false;
              }}
            >
              <div aria-hidden="true" className="mx-auto h-full w-px bg-active-ring/80" />
            </div>
          </>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// the panel
// ---------------------------------------------------------------------------

const SECTION = "space-y-2 border-b border-hairline px-3 py-3";
const SECTION_TITLE = "text-[11px] tracking-[0.06em] text-ink-muted";
const BUTTON =
  "inline-flex h-7 items-center justify-center gap-1.5 rounded-[2px] border px-2.5 text-[12px] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring disabled:cursor-not-allowed disabled:opacity-40";
const BUTTON_IDLE = "border-hairline-strong bg-control text-ink-primary hover:bg-control-hover";
const BUTTON_ON = "border-active-ring/60 bg-control-hover text-ink-primary";

function HdrSlider({
  spec,
  value,
  disabled,
  onChange,
  onReset,
}: {
  spec: HdrSliderSpec;
  value: number;
  disabled: boolean;
  onChange: (v: number) => void;
  onReset: () => void;
}) {
  const edited = Math.abs(value - DEFAULT_HDR_RECIPE[spec.key]) > 1e-6;
  return (
    <label className="block space-y-1" title="双击滑块复位">
      <span className="flex items-baseline justify-between gap-2">
        <span className="text-[12px] text-ink-secondary">{spec.label}</span>
        <output
          data-testid={`hdr-value-${spec.key}`}
          className={`exif-mono text-[11px] ${edited ? "text-ink-primary" : "text-ink-muted"}`}
        >
          {formatHdrValue(value, spec)}
        </output>
      </span>
      <input
        type="range"
        min={spec.min}
        max={spec.max}
        step={spec.step}
        value={value}
        disabled={disabled}
        aria-label={spec.label}
        onChange={(e) => onChange(Number(e.target.value))}
        onDoubleClick={onReset}
        className="block h-1 w-full cursor-pointer accent-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring disabled:cursor-not-allowed disabled:opacity-40"
      />
    </label>
  );
}

export interface HdrStudioPanelProps {
  studio: HdrStudio;
  onClose: () => void;
}

export function HdrStudioPanel({ studio, onClose }: HdrStudioPanelProps) {
  const hdrDisplay = useHdrDisplay();
  const { recipe, server, ready, busy, dirty } = studio;
  const meta = studio.preview?.meta ?? null;
  const locked = !ready || busy;

  const status = !ready
    ? "正在读取配方…"
    : dirty
      ? "有未保存的调整"
      : server?.saved
        ? "配方已保存"
        : "默认参数（未保存）";

  return (
    <aside
      aria-label="HDR 暗房"
      data-testid="hdr-studio-panel"
      className="darkroom-scroll flex w-[296px] shrink-0 flex-col overflow-y-auto border-l border-hairline bg-panel"
    >
      <div className="flex h-11 shrink-0 items-center justify-between border-b border-hairline px-3">
        <h2 className="text-[13px] font-medium text-ink-primary">HDR 暗房</h2>
        <div className="flex items-center gap-2">
          <span
            aria-live="polite"
            className={`exif-mono text-[11px] text-ink-muted ${studio.rendering ? "" : "invisible"}`}
          >
            渲染中…
          </span>
          <button
            type="button"
            aria-label="关闭 HDR 暗房"
            title="关闭 (H / Esc)"
            onClick={onClose}
            className="rounded-[3px] p-1 text-ink-muted hover:bg-control-hover hover:text-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring"
          >
            <X size={15} />
          </button>
        </div>
      </div>

      <section className={SECTION}>
        <div
          data-testid="hdr-display-badge"
          data-hdr-display={hdrDisplay ? "true" : "false"}
          className={`rounded-[2px] border px-2 py-1 text-[11px] leading-4 ${
            hdrDisplay
              ? "border-hairline-strong bg-control text-ink-primary"
              : "border-hairline bg-surface text-ink-secondary"
          }`}
        >
          {hdrDisplay ? "HDR 显示器已激活" : "SDR 屏幕（显示 SDR 回退，导出仍含 HDR Gain Map）"}
        </div>
        <dl className="exif-mono space-y-0.5 text-[11px] text-ink-secondary">
          <div className="flex justify-between gap-2">
            <dt>实测高光余量</dt>
            <dd data-testid="hdr-meta-headroom" className="text-ink-primary">
              {meta?.headroomMax != null ? `+${meta.headroomMax.toFixed(2)} EV` : "—"}
            </dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt>RAW 峰值</dt>
            <dd data-testid="hdr-meta-peak" className="text-ink-primary">
              {meta?.peakLinear != null ? `${meta.peakLinear.toFixed(2)}×` : "—"}
            </dd>
          </div>
        </dl>
        {studio.recipeError && (
          <p role="alert" className="text-[11px] leading-4 text-reject-hard-soft">
            读取配方失败，已使用默认参数：{studio.recipeError}
          </p>
        )}
        {studio.previewError && (
          <p role="alert" className="text-[11px] leading-4 text-reject-hard-soft">
            HDR 预览失败：{studio.previewError}
          </p>
        )}
      </section>

      <section className={SECTION}>
        <h3 className={SECTION_TITLE}>预设</h3>
        <div className="grid grid-cols-3 gap-1.5">
          {HDR_PRESETS.map((p) => {
            const on = recipe.preset === p.key;
            return (
              <button
                key={p.key}
                type="button"
                aria-pressed={on}
                disabled={locked || !server?.presets?.[p.key]}
                onClick={() => studio.applyPreset(p.key)}
                className={`${BUTTON} px-1 ${on ? BUTTON_ON : BUTTON_IDLE}`}
              >
                {p.label}
              </button>
            );
          })}
        </div>
      </section>

      <section className={`${SECTION} space-y-3`}>
        <h3 className={SECTION_TITLE}>调整</h3>
        {HDR_SLIDERS.map((spec) => (
          <HdrSlider
            key={spec.key}
            spec={spec}
            value={recipe[spec.key]}
            disabled={!ready}
            onChange={(v) => studio.setParam(spec.key, v)}
            onReset={() => studio.resetParam(spec.key)}
          />
        ))}
      </section>

      <section className={`${SECTION} border-b-0`}>
        <p data-testid="hdr-recipe-status" className="text-[11px] text-ink-muted">
          {status}
        </p>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={locked || (!dirty && server?.saved === true)}
            onClick={() => void studio.save()}
            className={`${BUTTON} ${BUTTON_IDLE}`}
          >
            <Save size={13} />
            保存配方
          </button>
          <button
            type="button"
            disabled={locked}
            onClick={() => void studio.reset()}
            className={`${BUTTON} ${BUTTON_IDLE}`}
          >
            <RotateCcw size={13} />
            重置
          </button>
        </div>
        <button
          type="button"
          disabled={locked}
          onClick={() => void studio.download()}
          className={`${BUTTON} ${BUTTON_IDLE} w-full`}
        >
          <Download size={13} />
          下载全尺寸 Ultra HDR (.jpg)
        </button>
        {server?.export_dir_configured === true && (
          <button
            type="button"
            disabled={locked}
            onClick={() => void studio.exportToNas()}
            className={`${BUTTON} ${BUTTON_IDLE} w-full`}
          >
            <FolderOutput size={13} />
            导出到 NAS 目录
          </button>
        )}
        {server?.last_export_relpath && (
          <p className="exif-mono break-all text-[11px] leading-4 text-ink-muted">
            上次导出：{server.last_export_relpath}
          </p>
        )}
        <p className="text-[11px] leading-4 text-ink-muted">配方只保存在索引中，原片与 Lightroom 目录不会被改动。</p>
      </section>
    </aside>
  );
}
