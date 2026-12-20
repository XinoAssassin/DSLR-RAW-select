/**
 * The loupe: one photo on the full stage, either the ICC-managed preview or the 1:1 focus crop,
 * with focus peaking, the focus-crop reticle, a viewfinder HUD and the filmstrip. With the HDR
 * Studio open the stage shows the live Ultra HDR render instead and the studio's panel docks on
 * the right.
 */
import { ChevronLeft, ChevronRight, Crosshair } from "lucide-react";
import { useState } from "react";

import { photoFocusCropUrl, photoPreviewUrl } from "../api/client";
import {
  formatAperture,
  formatFocal,
  formatIso,
  formatQualityPct,
  formatShutter,
  type PhotoView,
  type PreviewColorSpace,
} from "../api/types";
import { useDarkroom } from "../state/useDarkroomStore";
import { Filmstrip, ReasonChip, statusEdgeClass } from "./Filmstrip";
import { HDR_PREVIEW_LONG_SIDE, HdrStage, HdrStudioPanel, useHdrStudio } from "./HdrStudioPanel";
import { PeakingControls, PeakingImage, toolButtonClass } from "./PeakingImage";

const COLOR_SPACE_LABEL: Record<PreviewColorSpace, string> = {
  adobe_rgb: "Adobe RGB",
  srgb: "sRGB",
};

const CROP_SOURCE_LABEL: Record<string, string> = {
  face_af: "对焦点·人脸",
  face: "人脸眼部",
  af_point: "相机对焦点",
  saliency_focus: "主体焦点",
  saliency: "显著主体",
  sharpest_tile: "清晰区域",
};

export function cropSourceLabel(photo: Pick<PhotoView, "focus_crop_box">): string | null {
  const source = photo.focus_crop_box?.source;
  return source ? (CROP_SOURCE_LABEL[source] ?? null) : null;
}

const BADGE =
  "exif-mono rounded-[2px] border border-hairline bg-panel/90 px-1.5 text-[11px] leading-5 text-ink-secondary";
const ACTION =
  "inline-flex h-7 items-center gap-1.5 rounded-[2px] border px-2.5 text-[12px] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";
const ACTION_IDLE = "border-hairline-strong bg-control text-ink-primary hover:bg-control-hover";
const NAV =
  "absolute top-1/2 z-10 -translate-y-1/2 rounded-[2px] p-1.5 text-ink-muted hover:bg-panel/90 hover:text-ink-primary disabled:opacity-0 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";

function Key({ children }: { children: string }) {
  return <span className="exif-mono text-[11px] opacity-60">{children}</span>;
}

export function LoupeView() {
  const {
    activePhoto,
    activeIndex,
    visiblePhotos,
    loupeZoom1to1,
    setLoupeZoom1to1,
    toggleLoupeZoom,
    peaking,
    setPeaking,
    togglePeaking,
    stepPhoto,
    markPhoto,
    acceptSuggestion,
    setViewMode,
    hdrStudioOpen,
    setHdrStudioOpen,
    toggleHdrStudio,
    hdrSplitCompare,
    toggleHdrSplitCompare,
  } = useDarkroom();
  const [reticleOn, setReticleOn] = useState(true);
  const [splitPct, setSplitPct] = useState(50);
  const hdr = useHdrStudio(hdrStudioOpen ? activePhoto : null);

  if (!activePhoto) {
    return (
      <div className="flex min-h-0 flex-1 flex-col bg-stage">
        <div className="flex min-h-0 flex-1 items-center justify-center text-[13px] text-ink-secondary">
          没有可查看的照片
        </div>
      </div>
    );
  }

  const photo = activePhoto;
  const hasCrop = photo.focus_crop_key !== null;
  const showingCrop = loupeZoom1to1 && hasCrop;
  const src = showingCrop
    ? photoFocusCropUrl(photo.id, photo.focus_crop_key)
    : photo.preview_orig_key
      ? photoPreviewUrl(photo.id, photo.preview_orig_key)
      : null;
  const canReticle = !showingCrop && Boolean(photo.focus_crop_box);
  const cropSource = cropSourceLabel(photo);
  const exif = photo.exif_summary ?? photo.exif;
  const reason = photo.reasons[0];
  const hdrToggle = (
    <button
      type="button"
      aria-pressed={hdrStudioOpen}
      title="HDR 暗房 (H)"
      onClick={toggleHdrStudio}
      className={toolButtonClass(hdrStudioOpen)}
    >
      HDR
      <span className="exif-mono text-ink-muted">H</span>
    </button>
  );

  return (
    <div className="flex min-h-0 flex-1 bg-stage">
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <div aria-hidden="true" className={`h-[2px] shrink-0 ${statusEdgeClass(photo)}`} />

        <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden p-4">
          {hdrStudioOpen ? (
            <HdrStage
              photo={photo}
              studio={hdr}
              split={hdrSplitCompare}
              splitPct={splitPct}
              onSplitPctChange={setSplitPct}
            />
          ) : (
            <PeakingImage
              src={src}
              alt={photo.stem}
              peaking={peaking}
              focusCropBox={photo.focus_crop_box}
              showFocusReticle={canReticle && reticleOn}
              onDoubleClick={toggleLoupeZoom}
            />
          )}

          <div className="pointer-events-none absolute left-3 top-3 z-10 flex flex-col items-start gap-1">
            {hdrStudioOpen ? (
              hdr.preview ? (
                <span className={BADGE}>Ultra HDR Gain Map · {HDR_PREVIEW_LONG_SIDE}px 预览</span>
              ) : hdr.previewError ? (
                <span className={`${BADGE} font-sans`}>HDR 预览失败，显示普通预览</span>
              ) : (
                <span data-testid="hdr-decoding-badge" className={`${BADGE} font-sans`}>
                  正在解码 16-bit 线性 RAW…
                </span>
              )
            ) : showingCrop ? (
              <span className={BADGE}>
                1:1 对焦切片 · 768px{cropSource ? ` · ${cropSource}` : ""}
              </span>
            ) : (
              photo.preview_cs && src && <span className={BADGE}>{COLOR_SPACE_LABEL[photo.preview_cs]}</span>
            )}
            {!hdrStudioOpen && loupeZoom1to1 && !hasCrop && (
              <span className={`${BADGE} pointer-events-auto flex items-center gap-2 font-sans`}>
                当前照片暂无 1:1 焦点切片（可能为仅归档模式）
                <button
                  type="button"
                  onClick={() => setLoupeZoom1to1(false)}
                  className="text-ink-primary underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring"
                >
                  返回完整预览
                </button>
              </span>
            )}
          </div>

          <div className="absolute right-3 top-3 z-10 flex items-center gap-1.5 rounded-[2px] border border-hairline bg-panel/90 p-1">
            {hdrStudioOpen ? (
              <>
                <button
                  type="button"
                  aria-pressed={hdrSplitCompare}
                  title="SDR / HDR 分屏对比 (\)"
                  onClick={toggleHdrSplitCompare}
                  className={toolButtonClass(hdrSplitCompare)}
                >
                  分屏对比
                  <span className="exif-mono text-ink-muted">\</span>
                </button>
                {hdrSplitCompare && (
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={1}
                    value={splitPct}
                    aria-label="分屏位置"
                    title={`分屏位置 ${Math.round(splitPct)}%（双击居中）`}
                    onChange={(e) => setSplitPct(Number(e.target.value))}
                    onDoubleClick={() => setSplitPct(50)}
                    className="h-1 w-20 cursor-pointer accent-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring"
                  />
                )}
                {hdrToggle}
              </>
            ) : (
              <>
                <button
                  type="button"
                  aria-pressed={loupeZoom1to1}
                  title="1:1 放大 (Z)"
                  onClick={toggleLoupeZoom}
                  className={toolButtonClass(loupeZoom1to1)}
                >
                  1:1 放大
                  <span className="exif-mono text-ink-muted">Z</span>
                </button>
                <PeakingControls peaking={peaking} setPeaking={setPeaking} togglePeaking={togglePeaking} />
                {canReticle && (
                  <button
                    type="button"
                    aria-pressed={reticleOn}
                    aria-label="焦点切片位置框"
                    title="显示 1:1 焦点切片的取景位置"
                    onClick={() => setReticleOn((on) => !on)}
                    className={toolButtonClass(reticleOn)}
                  >
                    <Crosshair size={13} />
                  </button>
                )}
                {hdrToggle}
              </>
            )}
          </div>

          <button
            type="button"
            aria-label="上一张"
            title="上一张 (←)"
            disabled={activeIndex <= 0}
            onClick={() => stepPhoto(-1)}
            className={`${NAV} left-2`}
          >
            <ChevronLeft size={20} />
          </button>
          <button
            type="button"
            aria-label="下一张"
            title="下一张 (→)"
            disabled={activeIndex >= visiblePhotos.length - 1}
            onClick={() => stepPhoto(1)}
            className={`${NAV} right-2`}
          >
            <ChevronRight size={20} />
          </button>
        </div>

        <div
          data-testid="loupe-hud"
          className="flex h-11 shrink-0 items-center justify-between gap-3 border-t border-hairline bg-panel px-4"
        >
          <div className="flex min-w-0 items-center gap-3">
            <span className="exif-mono shrink-0 text-[11px] text-ink-muted">
              {activeIndex + 1} / {visiblePhotos.length}
            </span>
            <span className="exif-mono min-w-0 truncate text-[12px] text-ink-primary">{photo.stem}</span>
            <span className="exif-mono shrink-0 whitespace-nowrap text-[11px] text-ink-secondary">
              {formatShutter(exif?.shutter_s)} · {formatAperture(exif?.f_number)} · {formatIso(exif?.iso)} ·{" "}
              {formatFocal(exif?.focal_35mm, photo.exif?.focal_length_mm)} · {formatQualityPct(photo.quality_pct)}
            </span>
            {reason !== undefined && <ReasonChip reason={reason} />}
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              aria-pressed={photo.user_pick === 1}
              onClick={() => void markPhoto(photo.id, { user_pick: 1 })}
              className={`${ACTION} ${photo.user_pick === 1 ? "border-pick/50 bg-pick/20 text-pick" : ACTION_IDLE}`}
            >
              保留<Key>P</Key>
            </button>
            <button
              type="button"
              aria-pressed={photo.user_pick === 0}
              onClick={() => void markPhoto(photo.id, { user_pick: 0 })}
              className={`${ACTION} ${ACTION_IDLE}`}
            >
              未定<Key>U</Key>
            </button>
            <button
              type="button"
              aria-pressed={photo.user_pick === -1}
              onClick={() => void markPhoto(photo.id, { user_pick: -1 })}
              className={`${ACTION} ${
                photo.user_pick === -1 ? "border-reject-hard/50 bg-reject-hard/20 text-reject-hard" : ACTION_IDLE
              }`}
            >
              标废<Key>X</Key>
            </button>
            <button
              type="button"
              title={photo.deletable ? "采纳模型建议：标废" : "采纳模型建议：保留"}
              onClick={() => void acceptSuggestion(photo.id)}
              className={`${ACTION} ${ACTION_IDLE}`}
            >
              采纳建议<Key>A</Key>
            </button>
            <button type="button" onClick={() => setViewMode("compare")} className={`${ACTION} ${ACTION_IDLE}`}>
              并排对比<Key>C</Key>
            </button>
          </div>
        </div>

        <Filmstrip />
      </div>
      {hdrStudioOpen && <HdrStudioPanel studio={hdr} onClose={() => setHdrStudioOpen(false)} />}
    </div>
  );
}
