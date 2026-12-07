/**
 * The 78px thumbnail rail under the loupe and compare stages, plus the small status helpers the
 * grid, loupe and compare views share with it (edge-bar colour, reason chip, virtualizer rect).
 */
import { observeElementRect, useVirtualizer, type Rect, type Virtualizer } from "@tanstack/react-virtual";
import { memo, useEffect, useRef } from "react";

import { photoThumbUrl } from "../api/client";
import { getReasonMeta, type PhotoView, type ReasonTone } from "../api/types";
import { useDarkroom } from "../state/useDarkroomStore";

// ---------------------------------------------------------------------------
// shared status helpers
// ---------------------------------------------------------------------------

/** The 2px edge bar: the user's own mark wins, else the model's tier; 'keep' stays dark. */
export function statusEdgeClass(photo: Pick<PhotoView, "user_pick" | "tier">): string {
  if (photo.user_pick === 1) return "bg-pick";
  if (photo.user_pick === -1) return "bg-reject-hard";
  switch (photo.tier) {
    case "reject_hard":
      return "bg-reject-hard";
    case "reject_dup":
      return "bg-reject-dup";
    case "review_suspect":
      return "bg-suspect";
    default:
      return "bg-transparent";
  }
}

const REASON_TONE_CLASS: Record<ReasonTone, string> = {
  hard: "border-reject-hard/50 text-reject-hard",
  dup: "border-reject-dup/50 text-reject-dup",
  suspect: "border-suspect/50 text-suspect",
  muted: "border-hairline-strong text-ink-secondary",
};

export function ReasonChip({ reason }: { reason: string }) {
  const meta = getReasonMeta(reason);
  return (
    <span
      title={meta.hint}
      className={`inline-flex shrink-0 items-center rounded-[2px] border px-1 text-[11px] leading-4 ${REASON_TONE_CLASS[meta.tone]}`}
    >
      {meta.label}
    </span>
  );
}

const FALLBACK_RECT: Rect = { width: 1024, height: 768 };

/** The virtualizer's rect observer, except that a 0-sized viewport (jsdom, or a container that
 *  is not laid out yet) reports a fallback size, so the first rows always render. */
export function observeElementRectWithFallback<T extends Element>(
  instance: Virtualizer<T, Element>,
  cb: (rect: Rect) => void,
) {
  return observeElementRect(instance, (rect) =>
    cb({
      width: rect.width > 0 ? rect.width : FALLBACK_RECT.width,
      height: rect.height > 0 ? rect.height : FALLBACK_RECT.height,
    }),
  );
}

// ---------------------------------------------------------------------------
// the rail
// ---------------------------------------------------------------------------

const THUMB_W = 76;
const THUMB_H = 56;
const THUMB_GAP = 4;

interface FilmThumbProps {
  photo: PhotoView;
  active: boolean;
  onSelect: (id: number) => void;
}

const FilmThumb = memo(function FilmThumb({ photo, active, onSelect }: FilmThumbProps) {
  return (
    <button
      type="button"
      data-testid={`filmstrip-thumb-${photo.id}`}
      aria-label={photo.stem}
      aria-current={active ? "true" : undefined}
      title={photo.stem}
      onClick={() => onSelect(photo.id)}
      style={{ width: THUMB_W, height: THUMB_H }}
      className={`relative block overflow-hidden rounded-[2px] border-2 bg-stage focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring ${
        active ? "border-active-ring" : "border-transparent opacity-70 hover:opacity-100"
      }`}
    >
      {photo.thumb_key && (
        <img
          src={photoThumbUrl(photo.id, photo.thumb_key)}
          alt=""
          loading="lazy"
          decoding="async"
          draggable={false}
          className="h-full w-full object-contain"
        />
      )}
      <span aria-hidden="true" className={`absolute inset-x-0 top-0 h-[2px] ${statusEdgeClass(photo)}`} />
    </button>
  );
});

export function Filmstrip() {
  const { visiblePhotos, activeIndex, activePhotoId, setActivePhotoId } = useDarkroom();
  const railRef = useRef<HTMLDivElement>(null);

  const virtualizer = useVirtualizer({
    count: visiblePhotos.length,
    horizontal: true,
    getScrollElement: () => railRef.current,
    estimateSize: () => THUMB_W + THUMB_GAP,
    getItemKey: (i) => visiblePhotos[i]?.id ?? i,
    overscan: 8,
    paddingStart: 8,
    paddingEnd: 8,
    observeElementRect: observeElementRectWithFallback,
  });

  useEffect(() => {
    if (activeIndex >= 0) virtualizer.scrollToIndex(activeIndex, { align: "auto", behavior: "smooth" });
  }, [activeIndex, virtualizer]);

  return (
    <div
      ref={railRef}
      data-testid="filmstrip"
      aria-label="胶片条"
      className="darkroom-scroll h-[78px] shrink-0 overflow-x-auto overflow-y-hidden border-t border-hairline bg-panel"
    >
      <div className="relative h-full" style={{ width: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map((item) => {
          const photo = visiblePhotos[item.index];
          if (!photo) return null;
          return (
            <div
              key={item.key}
              className="absolute left-0 top-0 flex h-full items-center"
              style={{ width: item.size, transform: `translateX(${item.start}px)` }}
            >
              <FilmThumb photo={photo} active={photo.id === activePhotoId} onSelect={setActivePhotoId} />
            </div>
          );
        })}
      </div>
    </div>
  );
}
