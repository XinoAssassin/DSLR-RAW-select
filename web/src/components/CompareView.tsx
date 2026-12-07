/**
 * The compare table: 2 or 4 frames of a burst / scene side by side, each with its ICC preview
 * and its 1:1 focus crop, under one shared focus-peaking setting so the sharpest frame shows.
 */
import { useState, type MouseEvent } from "react";

import { photoFocusCropUrl, photoPreviewUrl } from "../api/client";
import {
  formatAperture,
  formatIso,
  formatQualityPct,
  formatShutter,
  type MarkRequest,
  type PhotoView,
} from "../api/types";
import type { PeakingConfig } from "../lib/focusPeaking";
import { useDarkroom, type CompareCount } from "../state/useDarkroomStore";
import { Filmstrip, ReasonChip, statusEdgeClass } from "./Filmstrip";
import { PeakingControls, PeakingImage, toolButtonClass } from "./PeakingImage";

const SLOT_BUTTON =
  "inline-flex h-5 items-center gap-1 rounded-[2px] border px-1.5 text-[11px] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";
const SLOT_BUTTON_IDLE = "border-hairline-strong bg-control text-ink-secondary hover:bg-control-hover hover:text-ink-primary";

/** What the compared frames have in common, nearest relation first. */
export function compareContextLabel(photos: readonly PhotoView[]): string {
  const first = photos[0];
  if (!first || photos.length < 2) return "相邻帧对比";
  if (first.group_id != null && photos.every((p) => p.group_id === first.group_id)) return "连拍组对比";
  if (first.scene_id != null && photos.every((p) => p.scene_id === first.scene_id)) return "同场景对比";
  return "相邻帧对比";
}

/** The frame with the highest quality percentile; null unless at least two frames have one. */
export function bestQualityPhotoId(photos: readonly PhotoView[]): number | null {
  let best: PhotoView | null = null;
  let scored = 0;
  for (const p of photos) {
    if (p.quality_pct == null) continue;
    scored += 1;
    if (!best || p.quality_pct > (best.quality_pct ?? -Infinity)) best = p;
  }
  return scored >= 2 && best ? best.id : null;
}

interface CompareSlotProps {
  photo: PhotoView;
  active: boolean;
  best: boolean;
  peaking: PeakingConfig;
  showSyncedCrop: boolean;
  cropOnly: boolean;
  onSelect: (id: number) => void;
  onMark: (id: number, patch: MarkRequest) => void;
  onOpenLoupe: (id: number) => void;
}

function CompareSlot({
  photo,
  active,
  best,
  peaking,
  showSyncedCrop,
  cropOnly,
  onSelect,
  onMark,
  onOpenLoupe,
}: CompareSlotProps) {
  const exif = photo.exif_summary ?? photo.exif;
  const reason = photo.reasons[0];
  const previewSrc = photo.preview_orig_key ? photoPreviewUrl(photo.id, photo.preview_orig_key) : null;
  const cropSrc = photo.focus_crop_key ? photoFocusCropUrl(photo.id, photo.focus_crop_key) : null;
  const act = (fn: () => void) => (e: MouseEvent) => {
    e.stopPropagation();
    fn();
  };

  const preview = <PeakingImage src={previewSrc} alt={photo.stem} peaking={peaking} className="flex-1" />;
  const crop = (
    <PeakingImage
      src={cropSrc}
      alt={`${photo.stem} 1:1 焦点切片`}
      peaking={peaking}
      emptyLabel="暂无 1:1 切片"
      className="flex-1"
    />
  );

  return (
    <div
      data-testid={`compare-slot-${photo.id}`}
      aria-current={active ? "true" : undefined}
      onClick={() => onSelect(photo.id)}
      className={`flex min-h-0 min-w-0 flex-col overflow-hidden rounded-[2px] border ${
        active ? "border-active-ring" : "border-hairline"
      }`}
    >
      <div aria-hidden="true" className={`h-[2px] shrink-0 ${statusEdgeClass(photo)}`} />

      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-hairline bg-panel px-2.5 py-1.5">
        <div className="flex min-w-0 items-center gap-2">
          <span className="exif-mono min-w-0 truncate text-[11px] text-ink-primary">{photo.stem}</span>
          <span className="exif-mono shrink-0 text-[11px] text-ink-secondary">
            {formatQualityPct(photo.quality_pct)}
          </span>
          {reason !== undefined ? (
            <ReasonChip reason={reason} />
          ) : (
            best && (
              <span className="shrink-0 rounded-[2px] border border-pick/50 px-1 text-[11px] leading-4 text-pick">
                同组最高分
              </span>
            )
          )}
          <span className="exif-mono hidden shrink-0 whitespace-nowrap text-[11px] text-ink-muted lg:inline">
            {formatShutter(exif?.shutter_s)} · {formatAperture(exif?.f_number)} · {formatIso(exif?.iso)}
          </span>
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            title="保留 (P)"
            aria-label="保留"
            aria-pressed={photo.user_pick === 1}
            onClick={act(() => onMark(photo.id, { user_pick: photo.user_pick === 1 ? 0 : 1 }))}
            className={`${SLOT_BUTTON} ${
              photo.user_pick === 1 ? "border-pick/50 bg-pick/20 text-pick" : SLOT_BUTTON_IDLE
            }`}
          >
            <span className="exif-mono">P</span>保留
          </button>
          <button
            type="button"
            title="标废 (X)"
            aria-label="标废"
            aria-pressed={photo.user_pick === -1}
            onClick={act(() => onMark(photo.id, { user_pick: photo.user_pick === -1 ? 0 : -1 }))}
            className={`${SLOT_BUTTON} ${
              photo.user_pick === -1
                ? "border-reject-hard/50 bg-reject-hard/20 text-reject-hard"
                : SLOT_BUTTON_IDLE
            }`}
          >
            <span className="exif-mono">X</span>标废
          </button>
          <button
            type="button"
            title="在灯箱中查看"
            onClick={act(() => onOpenLoupe(photo.id))}
            className={`${SLOT_BUTTON} ${SLOT_BUTTON_IDLE}`}
          >
            灯箱
          </button>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 gap-2 bg-stage p-2">
        {cropOnly ? (
          crop
        ) : showSyncedCrop ? (
          <>
            {preview}
            <div className="flex w-44 shrink-0 flex-col gap-1 border-l border-hairline pl-2 xl:w-56">
              <span className="exif-mono shrink-0 text-[11px] text-ink-muted">1:1 焦点</span>
              <div className="flex min-h-0 flex-1">{crop}</div>
            </div>
          </>
        ) : (
          preview
        )}
      </div>
    </div>
  );
}

export function CompareView() {
  const {
    comparePhotos,
    activePhotoId,
    setActivePhotoId,
    compareCount,
    setCompareCount,
    peaking,
    setPeaking,
    togglePeaking,
    markPhoto,
    setViewMode,
  } = useDarkroom();
  const [showSyncedCrop, setShowSyncedCrop] = useState(true);
  const [cropOnly, setCropOnly] = useState(false);

  const bestId = bestQualityPhotoId(comparePhotos);
  const mark = (id: number, patch: MarkRequest) => {
    void markPhoto(id, patch);
  };
  const openLoupe = (id: number) => {
    setActivePhotoId(id);
    setViewMode("loupe");
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-stage">
      <div className="flex h-10 shrink-0 items-center justify-between gap-3 border-b border-hairline bg-panel px-4">
        <div className="flex min-w-0 items-center gap-3">
          <span className="truncate text-[12px] text-ink-primary">
            {compareContextLabel(comparePhotos)}
            <span className="exif-mono ml-1.5 text-[11px] text-ink-muted">{comparePhotos.length} 张</span>
          </span>
          <div className="flex shrink-0 items-center gap-1" role="group" aria-label="对比数量">
            {([2, 4] as const satisfies readonly CompareCount[]).map((n) => (
              <button
                key={n}
                type="button"
                aria-pressed={compareCount === n}
                onClick={() => setCompareCount(n)}
                className={toolButtonClass(compareCount === n)}
              >
                {n} 联
              </button>
            ))}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            aria-pressed={showSyncedCrop}
            onClick={() => setShowSyncedCrop((on) => !on)}
            className={toolButtonClass(showSyncedCrop)}
          >
            同步 1:1 眼部切片
          </button>
          <button
            type="button"
            aria-pressed={cropOnly}
            onClick={() => setCropOnly((on) => !on)}
            className={toolButtonClass(cropOnly)}
          >
            仅看 1:1 切片
          </button>
          <span aria-hidden="true" className="mx-1 h-4 w-px bg-hairline" />
          <PeakingControls peaking={peaking} setPeaking={setPeaking} togglePeaking={togglePeaking} />
        </div>
      </div>

      {comparePhotos.length ? (
        <div
          data-testid="compare-grid"
          className={`grid min-h-0 flex-1 grid-cols-2 gap-3 p-3 ${
            compareCount === 4 ? "grid-rows-2" : "grid-rows-1"
          }`}
        >
          {comparePhotos.map((photo) => (
            <CompareSlot
              key={photo.id}
              photo={photo}
              active={photo.id === activePhotoId}
              best={photo.id === bestId}
              peaking={peaking}
              showSyncedCrop={showSyncedCrop}
              cropOnly={cropOnly}
              onSelect={setActivePhotoId}
              onMark={mark}
              onOpenLoupe={openLoupe}
            />
          ))}
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 items-center justify-center text-[13px] text-ink-secondary">
          没有可对比的照片
        </div>
      )}

      <Filmstrip />
    </div>
  );
}
