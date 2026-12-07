/**
 * The light table's contact sheet: a row-virtualized grid of slide mounts that stays smooth for
 * shoots of 1,000+ photos. Frames are never cropped (object-contain on the stage mat) and status
 * is carried by a 2px edge strip and small pips rather than badges over the picture.
 */
import { useVirtualizer } from "@tanstack/react-virtual";
import { Check, Layers, X } from "lucide-react";
import { memo, useCallback, useEffect, useLayoutEffect, useState, type MouseEvent, type ReactNode } from "react";

import { photoThumbUrl } from "../api/client";
import {
  TIER_META,
  formatAperture,
  formatQualityPct,
  formatShutter,
  type MarkRequest,
  type PhotoView,
} from "../api/types";
import { useDarkroom, type ViewMode } from "../state/useDarkroomStore";
import { ReasonChip, observeElementRectWithFallback, statusEdgeClass } from "./Filmstrip";

const GAP = 12;
const PAD = 12;
const FOOTER_H = 40;
/** jsdom and not-yet-laid-out containers report 0. */
const FALLBACK_WIDTH = 1024;

const QUICK_BUTTON =
  "inline-flex h-5 items-center gap-1 rounded-[2px] border border-hairline-strong bg-control px-1.5 text-[11px] text-ink-secondary hover:bg-control-hover hover:text-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";
const STATE_BUTTON =
  "rounded-[2px] border border-hairline-strong bg-control px-3 py-1 text-[12px] text-ink-primary hover:bg-control-hover focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";

function searchScorePct(score: number): string {
  const pct = score <= 1 ? score * 100 : score;
  return `${Math.round(Math.min(100, Math.max(0, pct)))}%`;
}

interface PhotoTileProps {
  photo: PhotoView;
  active: boolean;
  onSelect: (id: number) => void;
  onOpen: (id: number, mode: ViewMode) => void;
  onMark: (id: number, patch: MarkRequest) => void;
}

const PhotoTile = memo(function PhotoTile({ photo, active, onSelect, onOpen, onMark }: PhotoTileProps) {
  const stars = photo.user_stars ?? photo.model_stars;
  const reason = photo.reasons[0];
  const exif = photo.exif_summary ?? photo.exif;
  const quick = (fn: () => void) => (e: MouseEvent) => {
    e.stopPropagation();
    fn();
  };

  return (
    <div
      role="option"
      aria-selected={active}
      aria-label={photo.stem}
      data-testid={`grid-photo-${photo.id}`}
      onClick={() => onSelect(photo.id)}
      onDoubleClick={() => onOpen(photo.id, "loupe")}
      className={`group flex h-full min-w-0 cursor-default flex-col overflow-hidden rounded-[2px] border bg-panel ${
        active ? "border-active-ring ring-2 ring-active-ring" : "border-hairline hover:border-hairline-strong"
      }`}
    >
      <div aria-hidden="true" className={`h-[2px] shrink-0 ${statusEdgeClass(photo)}`} />

      <div className="relative min-h-0 flex-1 bg-stage">
        {photo.thumb_key ? (
          <img
            src={photoThumbUrl(photo.id, photo.thumb_key)}
            alt={photo.stem}
            loading="lazy"
            decoding="async"
            draggable={false}
            className="absolute inset-0 h-full w-full object-contain"
          />
        ) : (
          <div className="absolute inset-0 flex items-center justify-center text-[11px] text-ink-muted">
            缩略图未缓存
          </div>
        )}

        {"score" in photo && typeof photo.score === "number" && (
          <span
            title="语义搜索匹配度"
            className="exif-mono absolute bottom-1 left-1 rounded-[2px] bg-stage/80 px-1 text-[11px] leading-4 text-ink-secondary"
          >
            {searchScorePct(photo.score)}
          </span>
        )}

        <div className="absolute right-1 top-1 flex items-center gap-1">
          {photo.group_id && (
            <span title="连拍组" className="rounded-[2px] bg-stage/80 p-0.5 text-ink-secondary">
              <Layers size={11} aria-label="连拍组" />
            </span>
          )}
          {photo.user_pick === 1 && (
            <span title="已保留" className="rounded-[2px] bg-stage/80 p-0.5 text-pick">
              <Check size={11} strokeWidth={3} aria-label="已保留" />
            </span>
          )}
          {photo.user_pick === -1 && (
            <span title="已标废" className="rounded-[2px] bg-stage/80 p-0.5 text-reject-hard">
              <X size={11} strokeWidth={3} aria-label="已标废" />
            </span>
          )}
        </div>

        <div className="absolute inset-x-0 bottom-0 flex justify-center gap-1 bg-stage/80 py-1 opacity-0 transition-opacity focus-within:opacity-100 group-hover:opacity-100">
          <button
            type="button"
            title="保留 (P)"
            aria-pressed={photo.user_pick === 1}
            onClick={quick(() => onMark(photo.id, { user_pick: photo.user_pick === 1 ? 0 : 1 }))}
            onDoubleClick={(e) => e.stopPropagation()}
            className={`${QUICK_BUTTON} ${photo.user_pick === 1 ? "border-pick/50 text-pick" : ""}`}
          >
            保留<span className="exif-mono text-ink-muted">P</span>
          </button>
          <button
            type="button"
            title="标废 (X)"
            aria-pressed={photo.user_pick === -1}
            onClick={quick(() => onMark(photo.id, { user_pick: photo.user_pick === -1 ? 0 : -1 }))}
            onDoubleClick={(e) => e.stopPropagation()}
            className={`${QUICK_BUTTON} ${photo.user_pick === -1 ? "border-reject-hard/50 text-reject-hard" : ""}`}
          >
            标废<span className="exif-mono text-ink-muted">X</span>
          </button>
          <button
            type="button"
            title="并排对比 (C)"
            onClick={quick(() => onOpen(photo.id, "compare"))}
            onDoubleClick={(e) => e.stopPropagation()}
            className={QUICK_BUTTON}
          >
            对比<span className="exif-mono text-ink-muted">C</span>
          </button>
        </div>
      </div>

      <div
        className="flex shrink-0 flex-col justify-center gap-0.5 border-t border-hairline px-2"
        style={{ height: FOOTER_H }}
      >
        <div className="flex items-center gap-2">
          <span className="exif-mono min-w-0 flex-1 truncate text-[11px] text-ink-primary">{photo.stem}</span>
          {stars != null && stars > 0 && (
            <span
              className={`exif-mono shrink-0 text-[11px] ${photo.user_stars != null ? "text-ink-primary" : "text-ink-muted"}`}
              title={photo.user_stars != null ? "我的星级" : "模型星级"}
            >
              {stars}★
            </span>
          )}
          <span className="exif-mono shrink-0 text-[11px] text-ink-secondary" title="场次内质量百分位">
            {formatQualityPct(photo.quality_pct)}
          </span>
        </div>
        <div className="flex min-w-0 items-center gap-2">
          {reason !== undefined ? (
            <ReasonChip reason={reason} />
          ) : (
            <>
              {photo.tier && (
                <span className="shrink-0 text-[11px] text-ink-muted">{TIER_META[photo.tier].shortLabel}</span>
              )}
              <span className="exif-mono min-w-0 truncate text-[11px] text-ink-muted">
                {formatShutter(exif?.shutter_s)} · {formatAperture(exif?.f_number)}
              </span>
            </>
          )}
        </div>
      </div>
    </div>
  );
});

function GridState({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-3 bg-stage p-8 text-center text-[13px] text-ink-secondary">
      {children}
    </div>
  );
}

export function VirtualGrid() {
  const {
    visiblePhotos,
    activePhotoId,
    activeIndex,
    thumbSize,
    setActivePhotoId,
    setViewMode,
    markPhoto,
    hasMorePhotos,
    loadMorePhotos,
    reloadPhotos,
    photosLoading,
    photosError,
    filterPreset,
    setFilterPreset,
    searchQuery,
    searchResults,
    searchLoading,
    searchError,
    clearSearch,
  } = useDarkroom();

  const [scrollEl, setScrollEl] = useState<HTMLDivElement | null>(null);
  const [containerWidth, setContainerWidth] = useState(FALLBACK_WIDTH);

  useLayoutEffect(() => {
    if (!scrollEl) return;
    const measure = () => setContainerWidth(scrollEl.clientWidth > 0 ? scrollEl.clientWidth : FALLBACK_WIDTH);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(scrollEl);
    return () => ro.disconnect();
  }, [scrollEl]);

  const columns = Math.max(2, Math.floor((containerWidth - 2 * PAD + GAP) / (thumbSize + GAP)));
  // tiles stretch to fill the row, so the 3:2 image area follows the real tile width
  const tileWidth = (containerWidth - 2 * PAD - (columns - 1) * GAP) / columns;
  const rowHeight = Math.round(tileWidth * 0.72) + FOOTER_H + GAP;
  const rowCount = Math.ceil(visiblePhotos.length / columns);

  const virtualizer = useVirtualizer({
    count: rowCount,
    getScrollElement: () => scrollEl,
    estimateSize: () => rowHeight,
    overscan: 3,
    paddingStart: PAD,
    observeElementRect: observeElementRectWithFallback,
  });

  useEffect(() => {
    virtualizer.measure();
  }, [rowHeight, virtualizer]);

  const activeRow = activeIndex >= 0 ? Math.floor(activeIndex / columns) : -1;
  useEffect(() => {
    if (activeRow >= 0 && activeRow < rowCount) virtualizer.scrollToIndex(activeRow, { align: "auto" });
  }, [activeRow, rowCount, virtualizer]);

  const searching = searchResults !== null;
  const canLoadMore = hasMorePhotos && !searching;
  const virtualRows = virtualizer.getVirtualItems();
  const lastRowIndex = virtualRows[virtualRows.length - 1]?.index ?? -1;

  // the sentinel: reaching the last row pulls the next page (not after an error: no retry loop)
  useEffect(() => {
    if (canLoadMore && !photosLoading && !photosError && rowCount > 0 && lastRowIndex >= rowCount - 1) {
      void loadMorePhotos();
    }
  }, [canLoadMore, photosLoading, photosError, rowCount, lastRowIndex, loadMorePhotos]);

  const openPhoto = useCallback(
    (id: number, mode: ViewMode) => {
      setActivePhotoId(id);
      setViewMode(mode);
    },
    [setActivePhotoId, setViewMode],
  );
  const mark = useCallback(
    (id: number, patch: MarkRequest) => {
      void markPhoto(id, patch);
    },
    [markPhoto],
  );

  if (!visiblePhotos.length) {
    const narrowed = filterPreset !== "all" || searching || searchQuery !== "";
    if (searchLoading) return <GridState>正在搜索「{searchQuery}」…</GridState>;
    if (photosLoading) return <GridState>正在载入照片…</GridState>;
    if (searchError) {
      return (
        <GridState>
          <span className="text-reject-hard">搜索失败</span>
          <span className="text-[12px] text-ink-muted">{searchError}</span>
          <button type="button" className={STATE_BUTTON} onClick={clearSearch}>
            清除搜索
          </button>
        </GridState>
      );
    }
    if (photosError) {
      return (
        <GridState>
          <span className="text-reject-hard">照片载入失败</span>
          <span className="text-[12px] text-ink-muted">{photosError}</span>
          <button type="button" className={STATE_BUTTON} onClick={() => void reloadPhotos()}>
            重试
          </button>
        </GridState>
      );
    }
    return (
      <GridState>
        <span>{narrowed ? "没有匹配的照片" : "这个场次还没有照片"}</span>
        {narrowed ? (
          <button
            type="button"
            className={STATE_BUTTON}
            onClick={() => {
              setFilterPreset("all");
              clearSearch();
            }}
          >
            清除筛选与搜索
          </button>
        ) : (
          <span className="text-[12px] text-ink-muted">扫描一个目录后，照片会出现在这里</span>
        )}
      </GridState>
    );
  }

  return (
    <div
      ref={setScrollEl}
      data-testid="virtual-grid"
      className="darkroom-scroll min-h-0 flex-1 overflow-y-auto bg-stage"
    >
      <div role="listbox" aria-label="照片网格" className="relative w-full" style={{ height: virtualizer.getTotalSize() }}>
        {virtualRows.map((row) => {
          const start = row.index * columns;
          return (
            <div
              key={row.key}
              className="absolute left-0 top-0 grid w-full"
              style={{
                height: rowHeight - GAP,
                transform: `translateY(${row.start}px)`,
                gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`,
                columnGap: GAP,
                paddingLeft: PAD,
                paddingRight: PAD,
              }}
            >
              {visiblePhotos.slice(start, start + columns).map((photo) => (
                <PhotoTile
                  key={photo.id}
                  photo={photo}
                  active={photo.id === activePhotoId}
                  onSelect={setActivePhotoId}
                  onOpen={openPhoto}
                  onMark={mark}
                />
              ))}
            </div>
          );
        })}
      </div>

      {canLoadMore && (
        <div className="flex justify-center px-3 pb-4 pt-1">
          <button
            type="button"
            className={STATE_BUTTON}
            disabled={photosLoading}
            onClick={() => void loadMorePhotos()}
          >
            {photosLoading ? "正在载入…" : "加载更多照片"}
          </button>
        </div>
      )}
      {photosError && (
        <div className="px-3 pb-4 text-center text-[12px] text-reject-hard">载入失败：{photosError}</div>
      )}
    </div>
  );
}
