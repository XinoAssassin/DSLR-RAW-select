/**
 * The right rail: the active photo's 1:1 focus crop with focus peaking, its verdict and marks,
 * EXIF and face diagnostics, and its files with the companion cleanup.
 */
import { Check, CircleDashed, Sparkles, Star, Trash2, TriangleAlert, X } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";

import { photoFocusCropUrl } from "../api/client";
import {
  CATEGORY_META,
  CATEGORY_ORDER,
  TIER_META,
  formatAperture,
  formatBytes,
  formatCaptureTime,
  formatFocal,
  formatIso,
  formatQualityPct,
  formatShutter,
  getReasonMeta,
  type DiagnosticSourceKind,
  type PhotoFile,
  type PhotoView,
  type PreviewColorSpace,
  type RawHealth,
  type ReasonTone,
  type TierMeta,
  type UserPick,
} from "../api/types";
import { clearPeakingOverlay, renderPeakingOverlay, type PeakingConfig } from "../lib/focusPeaking";
import { useDarkroom } from "../state/useDarkroomStore";

const FOCUS_RING = "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";
const SECTION = "space-y-2.5 border-b border-hairline px-3 py-3";
const HEADING = "text-[11px] font-medium tracking-[0.06em] text-ink-secondary";
const BADGE = "rounded-[2px] border border-hairline px-1.5 text-[10px] leading-4 text-ink-secondary";

const CROP_SOURCE_LABEL: Record<string, string> = {
  face_af: "对焦点·人脸",
  face: "人脸眼部",
  af_point: "相机对焦点",
  saliency_focus: "主体焦点",
  saliency: "显著主体",
  sharpest_tile: "清晰区域",
};

const COLOR_SPACE_LABEL: Record<PreviewColorSpace, string> = {
  adobe_rgb: "Adobe RGB",
  srgb: "sRGB",
};

const RAW_HEALTH_LABEL: Record<RawHealth, string> = {
  ok: "正常",
  corrupt_raw: "原片损坏",
  unsupported_raw: "未支持格式",
};

const DIAGNOSTIC_LABEL: Record<DiagnosticSourceKind, string> = {
  libraw_half: "LibRaw 半尺寸",
  linear_dng_scaled_half: "线性 DNG 半尺寸",
  skipped_unsupported: "已跳过（不支持）",
  corrupt_raw: "原片损坏",
};

const TIER_TONE: Record<TierMeta["tone"], string> = {
  keep: "border-pick/40 text-pick",
  suspect: "border-suspect/40 text-suspect",
  dup: "border-reject-dup/40 text-reject-dup",
  hard: "border-reject-hard/40 text-reject-hard",
};

const REASON_TONE: Record<ReasonTone, string> = {
  hard: "border-reject-hard/40 text-reject-hard",
  dup: "border-reject-dup/40 text-reject-dup",
  suspect: "border-suspect/40 text-suspect",
  muted: "border-hairline-strong text-ink-secondary",
};

const PICKS: readonly { pick: UserPick; label: string; key: string; on: string }[] = [
  { pick: 1, label: "保留", key: "P", on: "border-pick/50 bg-pick/20 text-pick" },
  { pick: 0, label: "未定", key: "U", on: "border-hairline-strong bg-control text-ink-primary" },
  { pick: -1, label: "标废", key: "X", on: "border-reject-hard/50 bg-reject-hard/20 text-reject-hard" },
];

function fileIsTrashed(f: PhotoFile): boolean {
  return f.trash_orig_rel_path !== null || f.rel_path.startsWith("_trash/");
}

function fileExt(f: PhotoFile): string {
  return (f.ext || f.rel_path.slice(f.rel_path.lastIndexOf(".") + 1)).replace(/^\./, "").toUpperCase();
}

// ---------------------------------------------------------------------------
// 1:1 focus crop
// ---------------------------------------------------------------------------

function FocusCropLoupe({ photo, peaking, onOpen }: { photo: PhotoView; peaking: PeakingConfig; onOpen: () => void }) {
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const src = photo.focus_crop_key ? photoFocusCropUrl(photo.id, photo.focus_crop_key) : null;
  const loaded = src !== null && loadedSrc === src;
  const failed = src !== null && failedSrc === src;

  // an image served from the browser cache can be complete before its load event is handled
  useLayoutEffect(() => {
    const img = imgRef.current;
    if (src !== null && img && img.complete && img.naturalWidth > 0) {
      setLoadedSrc(src);
    }
  }, [src]);

  const { enabled, color, sensitivity, opacity } = peaking;
  useEffect(() => {
    const img = imgRef.current;
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (enabled && loaded && img) {
      renderPeakingOverlay(img, canvas, { color, sensitivity, ...(opacity !== undefined ? { opacity } : {}) });
    } else {
      clearPeakingOverlay(canvas);
    }
  }, [enabled, color, sensitivity, opacity, loaded, src]);

  if (!src || failed) {
    return (
      <div className="flex aspect-square w-full items-center justify-center rounded-[2px] border border-hairline bg-[#0e0e0f] px-6 text-center text-[11px] text-ink-muted">
        {failed ? "焦点切片加载失败" : "暂无 1:1 焦点切片（可能为仅归档模式或尚未初筛）"}
      </div>
    );
  }

  return (
    <button
      type="button"
      data-testid="inspector-focus-crop"
      title="在灯箱中以 1:1 查看"
      onClick={onOpen}
      className={`relative flex aspect-square w-full cursor-zoom-in items-center justify-center overflow-hidden rounded-[2px] border border-hairline bg-[#0e0e0f] ${FOCUS_RING}`}
    >
      <img
        ref={imgRef}
        src={src}
        alt={`${photo.stem} 焦点切片`}
        decoding="async"
        draggable={false}
        onLoad={() => setLoadedSrc(src)}
        onError={() => setFailedSrc(src)}
        className="max-h-full max-w-full object-contain"
      />
      <canvas
        ref={canvasRef}
        data-testid="inspector-peaking-canvas"
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 h-full w-full object-contain"
      />
    </button>
  );
}

// ---------------------------------------------------------------------------
// the panel
// ---------------------------------------------------------------------------

function Field({ label, children, wide }: { label: string; children: ReactNode; wide?: boolean }) {
  return (
    <div className={`min-w-0 ${wide ? "col-span-2" : ""}`}>
      <dt className="text-[10px] text-ink-muted">{label}</dt>
      <dd className="exif-mono truncate text-[12px] text-ink-primary">{children}</dd>
    </div>
  );
}

export function InspectorPanel() {
  const {
    rightRailOpen,
    activePhoto,
    peaking,
    togglePeaking,
    setPeaking,
    setLoupeZoom1to1,
    setViewMode,
    markPhoto,
    acceptSuggestion,
    setSceneCategory,
    moveFilesToTrash,
  } = useDarkroom();

  if (!rightRailOpen) return null;

  const shell =
    "darkroom-scroll flex min-h-0 w-[288px] shrink-0 flex-col overflow-y-auto border-l border-hairline bg-panel";

  if (!activePhoto) {
    return (
      <aside aria-label="光学检视" className={shell}>
        <div className="flex flex-1 items-center justify-center px-6 text-center text-[12px] text-ink-muted">
          选择一张照片查看光学检视信息
        </div>
      </aside>
    );
  }

  const photo = activePhoto;
  const cropSource = photo.focus_crop_box?.source ? CROP_SOURCE_LABEL[photo.focus_crop_box.source] : undefined;
  const tier = photo.tier ? TIER_META[photo.tier] : null;
  const qualityPct = photo.quality_pct === null ? null : Math.min(1, Math.max(0, photo.quality_pct <= 1 ? photo.quality_pct : photo.quality_pct / 100));
  const userStars = photo.user_stars ?? 0;
  const ex = photo.exif;
  const sum = photo.exif_summary;
  const face = photo.main_face;
  const companionBytes = photo.files
    .filter((f) => photo.companion_non_raw.includes(f.rel_path))
    .reduce((n, f) => n + f.size_bytes, 0);

  const openLoupe1to1 = () => {
    setLoupeZoom1to1(true);
    setViewMode("loupe");
  };

  return (
    <aside aria-label="光学检视" className={shell}>
      {/* 1. focus crop */}
      <section className={SECTION}>
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <h3 className={HEADING}>1:1 焦点切片</h3>
            {cropSource && <span className={BADGE}>{cropSource}</span>}
          </div>
          <div className="flex items-center gap-1.5">
            {peaking.enabled && (
              <>
                <button
                  type="button"
                  aria-label="峰值颜色：红"
                  aria-pressed={peaking.color === "red"}
                  onClick={() => setPeaking({ color: "red" })}
                  className={`h-2.5 w-2.5 rounded-full bg-peaking-red ${peaking.color === "red" ? "ring-1 ring-active-ring" : "opacity-50"} ${FOCUS_RING}`}
                />
                <button
                  type="button"
                  aria-label="峰值颜色：青"
                  aria-pressed={peaking.color === "cyan"}
                  onClick={() => setPeaking({ color: "cyan" })}
                  className={`h-2.5 w-2.5 rounded-full bg-peaking-cyan ${peaking.color === "cyan" ? "ring-1 ring-active-ring" : "opacity-50"} ${FOCUS_RING}`}
                />
              </>
            )}
            <button
              type="button"
              aria-pressed={peaking.enabled}
              title="峰值对焦 (E)"
              onClick={togglePeaking}
              className={`inline-flex h-6 items-center gap-1 rounded-[3px] border px-1.5 text-[11px] ${FOCUS_RING} ${
                peaking.enabled
                  ? "border-hairline-strong bg-control text-ink-primary"
                  : "border-hairline text-ink-secondary hover:bg-control-hover"
              }`}
            >
              峰值 <span className="exif-mono text-[10px] text-ink-muted">E</span>
            </button>
          </div>
        </div>
        <FocusCropLoupe photo={photo} peaking={peaking} onOpen={openLoupe1to1} />
        <p className="exif-mono truncate text-[11px] text-ink-secondary" title={photo.pixel_rel_path ?? photo.stem}>
          {photo.stem}
        </p>
      </section>

      {/* 2. verdict and marks */}
      <section className={SECTION}>
        <h3 className={HEADING}>判定与标记</h3>

        <div className="flex items-center justify-between gap-2">
          {tier ? (
            <span className={`rounded-[2px] border px-1.5 text-[11px] leading-5 ${TIER_TONE[tier.tone]}`}>
              {tier.label}
            </span>
          ) : (
            <span className={BADGE}>尚未初筛</span>
          )}
          <span className="exif-mono text-[11px] text-ink-secondary" title="模型星级">
            模型 {photo.model_stars != null ? "★".repeat(Math.max(0, Math.round(photo.model_stars))) || "☆" : "—"}
          </span>
        </div>

        <div className="space-y-1">
          <div className="flex items-baseline justify-between text-[10px] text-ink-muted">
            <span>场次内质量分位</span>
            <span className="exif-mono text-[11px] text-ink-primary">{formatQualityPct(photo.quality_pct)}</span>
          </div>
          <div aria-hidden="true" className="h-[3px] w-full overflow-hidden rounded-[1px] bg-hairline">
            <div className="h-full bg-ink-secondary" style={{ width: `${((qualityPct ?? 0) * 100).toFixed(1)}%` }} />
          </div>
        </div>

        <div className="flex items-center justify-between">
          <span className="text-[10px] text-ink-muted">我的星级</span>
          <div role="group" aria-label="我的星级" className="flex items-center gap-0.5">
            {[1, 2, 3, 4, 5].map((n) => (
              <button
                key={n}
                type="button"
                aria-label={`${n} 星`}
                aria-pressed={userStars >= n}
                title={userStars === n ? "再次点击清除星级" : `${n} 星 (${n})`}
                onClick={() => void markPhoto(photo.id, { user_stars: userStars === n ? 0 : n })}
                className={`rounded-[2px] p-0.5 ${FOCUS_RING} ${userStars >= n ? "text-ink-primary" : "text-ink-muted hover:text-ink-secondary"}`}
              >
                <Star size={13} fill={userStars >= n ? "currentColor" : "none"} />
              </button>
            ))}
          </div>
        </div>

        <div role="group" aria-label="标记" className="grid grid-cols-3 gap-1">
          {PICKS.map(({ pick, label, key, on }) => {
            const active = photo.user_pick === pick;
            const Icon = pick === 1 ? Check : pick === -1 ? X : CircleDashed;
            return (
              <button
                key={pick}
                type="button"
                aria-pressed={active}
                onClick={() => void markPhoto(photo.id, { user_pick: pick })}
                className={`inline-flex h-7 items-center justify-center gap-1 rounded-[3px] border text-[12px] ${FOCUS_RING} ${
                  active ? on : "border-hairline bg-control text-ink-secondary hover:bg-control-hover hover:text-ink-primary"
                }`}
              >
                <Icon size={12} />
                {label}
                <span className="exif-mono text-[10px] opacity-60">{key}</span>
              </button>
            );
          })}
        </div>
        <button
          type="button"
          disabled={!photo.tier}
          title={photo.deletable ? "AI 建议删除：标废" : "AI 建议保留：保留"}
          onClick={() => void acceptSuggestion(photo.id)}
          className={`inline-flex h-7 w-full items-center justify-center gap-1.5 rounded-[3px] border border-hairline text-[12px] text-ink-secondary hover:bg-control-hover hover:text-ink-primary disabled:opacity-40 ${FOCUS_RING}`}
        >
          <Sparkles size={12} />
          采纳 AI 建议 <span className="exif-mono text-[10px] opacity-60">(A)</span>
        </button>

        {photo.reasons.length > 0 && (
          <div className="flex flex-wrap gap-1">
            {photo.reasons.map((r) => {
              const meta = getReasonMeta(r);
              return (
                <span
                  key={r}
                  title={meta.hint}
                  className={`rounded-[2px] border px-1.5 text-[11px] leading-5 ${REASON_TONE[meta.tone]}`}
                >
                  {meta.label}
                </span>
              );
            })}
          </div>
        )}

        <div className="space-y-1">
          <div className="flex items-center justify-between">
            <span className="text-[10px] text-ink-muted">
              场景类别 <span className="exif-mono">K</span>
            </span>
            {photo.scene_category && (
              <span className={BADGE} data-testid="category-source">
                {photo.category_manual ? "手动" : "AI"}
              </span>
            )}
          </div>
          <div role="group" aria-label="场景类别" className="grid grid-cols-3 rounded-[3px] border border-hairline bg-stage p-0.5">
            {CATEGORY_ORDER.map((cat) => {
              const active = photo.scene_category === cat;
              return (
                <button
                  key={cat}
                  type="button"
                  aria-pressed={active}
                  disabled={!photo.scene_id}
                  title={CATEGORY_META[cat].hint}
                  onClick={() => void setSceneCategory(photo.id, cat)}
                  className={`h-6 rounded-[2px] text-[12px] disabled:opacity-40 ${FOCUS_RING} ${
                    active ? "bg-control text-ink-primary" : "text-ink-secondary hover:text-ink-primary"
                  }`}
                >
                  {CATEGORY_META[cat].label}
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* 3. EXIF and faces */}
      <section className={SECTION}>
        <h3 className={HEADING}>光学参数</h3>
        <dl data-testid="inspector-exif" className="grid grid-cols-2 gap-x-3 gap-y-2">
          <Field label="快门">{formatShutter(ex?.shutter_s ?? sum?.shutter_s)}</Field>
          <Field label="光圈">{formatAperture(ex?.f_number ?? sum?.f_number)}</Field>
          <Field label="ISO">{formatIso(ex?.iso ?? sum?.iso)}</Field>
          <Field label="焦距">{formatFocal(ex?.focal_35mm ?? sum?.focal_35mm, ex?.focal_length_mm)}</Field>
          <Field label="机身">{ex?.camera_model ?? sum?.camera_model ?? "—"}</Field>
          <Field label="色彩空间">{photo.preview_cs ? COLOR_SPACE_LABEL[photo.preview_cs] : "—"}</Field>
          <Field label="镜头" wide>
            <span title={ex?.lens_model ?? undefined}>{ex?.lens_model ?? "—"}</span>
          </Field>
          <Field label="拍摄时间" wide>
            {formatCaptureTime(photo.capture_time)}
          </Field>
          <Field label="原片健康">
            <span className={photo.raw_health === "ok" ? undefined : "text-reject-hard"}>
              {RAW_HEALTH_LABEL[photo.raw_health]}
            </span>
          </Field>
          <Field label="诊断通道">
            <span title={photo.diagnostic_source_kind ?? undefined}>
              {photo.diagnostic_source_kind ? DIAGNOSTIC_LABEL[photo.diagnostic_source_kind] : "—"}
            </span>
          </Field>
        </dl>

        {face && (
          <div data-testid="inspector-face" className="space-y-1.5 rounded-[2px] border border-hairline bg-surface/60 p-2">
            <div className="flex items-baseline justify-between">
              <span className="text-[11px] text-ink-secondary">人脸与眼部诊断</span>
              <span className="exif-mono text-[11px] text-ink-muted">{face.face_count} 张人脸</span>
            </div>
            <dl className="grid grid-cols-3 gap-2">
              <Field label="脸宽占比">{(face.width_ratio * 100).toFixed(1)}%</Field>
              <Field label="闭眼分">{face.blink_score?.toFixed(2) ?? "—"}</Field>
              <Field label="眼部锐度">{face.eye_sharpness_min?.toFixed(2) ?? "—"}</Field>
            </dl>
          </div>
        )}
      </section>

      {/* 4. files */}
      <section className={SECTION}>
        <h3 className={HEADING}>物理文件与伴生清理</h3>
        {photo.files.length === 0 ? (
          <p className="text-[11px] text-ink-muted">没有文件记录</p>
        ) : (
          <ul className="space-y-1">
            {photo.files.map((f) => {
              const trashed = fileIsTrashed(f);
              return (
                <li key={f.rel_path} title={f.trash_orig_rel_path ?? f.rel_path} className="flex items-center gap-2 text-[11px]">
                  <span className="exif-mono w-9 shrink-0 rounded-[2px] border border-hairline-strong text-center text-[10px] leading-4 text-ink-primary">
                    {fileExt(f)}
                  </span>
                  <span className="exif-mono min-w-0 flex-1 truncate text-ink-secondary">
                    {f.rel_path.slice(f.rel_path.lastIndexOf("/") + 1)}
                  </span>
                  <span className="exif-mono shrink-0 text-ink-secondary">{formatBytes(f.size_bytes)}</span>
                  <span className={`exif-mono shrink-0 ${trashed ? "text-reject-dup" : f.is_present ? "text-ink-muted" : "text-reject-hard"}`}>
                    {trashed ? "_trash" : f.is_present ? "在库" : "缺失"}
                  </span>
                </li>
              );
            })}
          </ul>
        )}

        {photo.has_redundant_arw_dng_pair && (
          <span className="inline-flex items-center gap-1 rounded-[2px] border border-suspect/40 px-1.5 text-[11px] leading-5 text-suspect">
            <TriangleAlert size={11} />
            含 ARW + DNG 双原片
          </span>
        )}

        {photo.has_companion_non_raw && (
          <button
            type="button"
            title={photo.companion_non_raw.join("\n")}
            onClick={() =>
              void moveFilesToTrash(photo.id, photo.companion_non_raw, `${photo.stem} 伴生非RAW`)
            }
            className={`inline-flex h-7 w-full items-center justify-center gap-1.5 rounded-[3px] border border-hairline-strong bg-control text-[12px] text-ink-primary hover:bg-control-hover ${FOCUS_RING}`}
          >
            <Trash2 size={12} />
            移出伴生非RAW至 _trash
            <span className="exif-mono text-[10px] text-ink-muted">
              {photo.companion_non_raw.length} · {formatBytes(companionBytes)}
            </span>
          </button>
        )}
      </section>
    </aside>
  );
}
