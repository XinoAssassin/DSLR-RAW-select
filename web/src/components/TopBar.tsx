/**
 * The two-tier darkroom header: the command bar (rails, wordmark and SSE pulse, view modes,
 * SigLIP 2 semantic search, the jobs / cleanup drawers, shortcuts) above the filter strip
 * (preset pills with live counts, result count, next-to-review jump, thumbnail size).
 */
import {
  Activity,
  ArrowUpRight,
  Columns2,
  Keyboard,
  LayoutGrid,
  LoaderCircle,
  Maximize2,
  PanelLeft,
  PanelRight,
  ScanSearch,
  Search,
  SkipForward,
  Trash2,
  X,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useMemo, useState, type FormEvent, type RefObject } from "react";

import type { JobStatus } from "../api/types";
import {
  FILTER_PRESETS,
  THUMB_SIZE_MAX,
  THUMB_SIZE_MIN,
  useDarkroom,
  type FilterPreset,
  type ShootTierCounts,
  type ViewMode,
} from "../state/useDarkroomStore";

const FOCUS_RING = "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";
const ICON_BUTTON = `inline-flex h-8 items-center gap-1.5 rounded-[3px] border px-2 text-[12px] ${FOCUS_RING}`;
const ICON_IDLE = "border-transparent text-ink-secondary hover:bg-control-hover hover:text-ink-primary";
const ICON_ACTIVE = "border-hairline-strong bg-control text-ink-primary";

const VIEW_MODES: readonly { mode: ViewMode; label: string; key: string; icon: LucideIcon }[] = [
  { mode: "grid", label: "网格", key: "G", icon: LayoutGrid },
  { mode: "loupe", label: "灯箱", key: "L", icon: Maximize2 },
  { mode: "compare", label: "对比", key: "C", icon: Columns2 },
];

const PRESET_COUNT: Record<FilterPreset, (c: ShootTierCounts) => number> = {
  all: (c) => c.total,
  deletable: (c) => c.deletable,
  suspect: (c) => c.review_suspect,
  burst_dup: (c) => c.reject_dup,
  picked: (c) => c.userPicked,
  rejected: (c) => c.userRejected,
  companion: (c) => c.companionCount,
  redundant_pair: (c) => c.redundantPairCount,
};

const PRESET_DOT: Partial<Record<FilterPreset, string>> = {
  deletable: "bg-reject-hard",
  suspect: "bg-suspect",
  burst_dup: "bg-reject-dup",
  picked: "bg-pick",
  rejected: "bg-reject-hard",
  companion: "bg-ink-muted",
  redundant_pair: "bg-suspect",
};

const ACTIVE_JOB: ReadonlySet<JobStatus> = new Set(["queued", "running"]);

/** A clean six-blade aperture: an inner hexagon whose edges run on to the barrel. */
const APERTURE_C = 12;
const APERTURE_R = 10;
const APERTURE_HEX = 4.6;
const APERTURE_BLADES = Array.from({ length: 6 }, (_, i) => {
  const a = ((i * 60 - 90) * Math.PI) / 180;
  const b = (((i - 1) * 60 - 90) * Math.PI) / 180;
  const vx = APERTURE_C + APERTURE_HEX * Math.cos(a);
  const vy = APERTURE_C + APERTURE_HEX * Math.sin(a);
  // extend the hexagon edge (previous vertex -> this vertex) until it meets the barrel
  let dx = vx - (APERTURE_C + APERTURE_HEX * Math.cos(b));
  let dy = vy - (APERTURE_C + APERTURE_HEX * Math.sin(b));
  const len = Math.hypot(dx, dy);
  dx /= len;
  dy /= len;
  const px = vx - APERTURE_C;
  const py = vy - APERTURE_C;
  const pd = px * dx + py * dy;
  const t = -pd + Math.sqrt(pd * pd - (px * px + py * py - APERTURE_R * APERTURE_R));
  return { x1: vx, y1: vy, x2: vx + dx * t, y2: vy + dy * t };
});
const APERTURE_HEX_POINTS = Array.from({ length: 6 }, (_, i) => {
  const a = ((i * 60 - 90) * Math.PI) / 180;
  return `${(APERTURE_C + APERTURE_HEX * Math.cos(a)).toFixed(2)},${(APERTURE_C + APERTURE_HEX * Math.sin(a)).toFixed(2)}`;
}).join(" ");

function ApertureMark() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ededee" strokeWidth="1.3" aria-hidden="true">
      <circle cx={APERTURE_C} cy={APERTURE_C} r={APERTURE_R} />
      <polygon points={APERTURE_HEX_POINTS} />
      {APERTURE_BLADES.map((l, i) => (
        <line key={i} x1={l.x1.toFixed(2)} y1={l.y1.toFixed(2)} x2={l.x2.toFixed(2)} y2={l.y2.toFixed(2)} />
      ))}
    </svg>
  );
}

export interface TopBarProps {
  /** Lets the global `/` hotkey focus the search box. */
  searchInputRef?: RefObject<HTMLInputElement | null>;
}

export function TopBar({ searchInputRef }: TopBarProps) {
  const {
    leftRailOpen,
    toggleLeftRail,
    rightRailOpen,
    toggleRightRail,
    sseConnected,
    viewMode,
    setViewMode,
    searchQuery,
    searchResults,
    searchLoading,
    searchError,
    runSearch,
    clearSearch,
    jobs,
    liveJobEvents,
    setJobsDrawerOpen,
    counts,
    pendingLrRejects,
    setCleanupDrawerOpen,
    setShortcutsModalOpen,
    filterPreset,
    setFilterPreset,
    visiblePhotos,
    photos,
    hasMorePhotos,
    jumpNextActionable,
    thumbSize,
    setThumbSize,
  } = useDarkroom();

  const [draft, setDraft] = useState(searchQuery);
  useEffect(() => setDraft(searchQuery), [searchQuery]);

  const activeJobs = useMemo(() => {
    const status = new Map<string, { status: JobStatus; done: number; total: number }>();
    for (const j of jobs) status.set(j.id, { status: j.status, done: j.done_count, total: j.total_count });
    for (const ev of Object.values(liveJobEvents)) {
      status.set(ev.job_id, { status: ev.job_status, done: ev.done, total: ev.total });
    }
    const active = [...status.values()].filter((s) => ACTIVE_JOB.has(s.status));
    const done = active.reduce((n, s) => n + s.done, 0);
    const total = active.reduce((n, s) => n + s.total, 0);
    return { count: active.length, pct: total > 0 ? Math.round((100 * done) / total) : null };
  }, [jobs, liveJobEvents]);

  const cleanupCount = counts.userRejected || pendingLrRejects.length;

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    void runSearch(draft);
  };
  const onClear = () => {
    setDraft("");
    clearSearch();
  };

  return (
    <header className="flex shrink-0 flex-col border-b border-hairline bg-panel">
      {/* row 1: commands */}
      <div className="flex h-12 items-center justify-between gap-3 px-3">
        <div className="flex shrink-0 items-center gap-3">
          <button
            type="button"
            aria-label="场次栏"
            aria-pressed={leftRailOpen}
            title="场次栏"
            onClick={toggleLeftRail}
            className={`${ICON_BUTTON} ${leftRailOpen ? ICON_ACTIVE : ICON_IDLE}`}
          >
            <PanelLeft size={15} />
          </button>

          <div className="flex items-center gap-2">
            <ApertureMark />
            <span className="text-[12px] font-semibold tracking-[0.14em] text-ink-primary">RAWSELECT</span>
            <span
              data-testid="sse-indicator"
              title={sseConnected ? "实时任务通道已连接" : "重连中"}
              aria-label={sseConnected ? "实时任务通道已连接" : "重连中"}
              className={`h-1.5 w-1.5 rounded-full ${sseConnected ? "sse-pulse bg-pick" : "bg-ink-muted"}`}
            />
          </div>

          <div role="group" aria-label="视图模式" className="flex items-center rounded-[3px] border border-hairline bg-stage p-0.5">
            {VIEW_MODES.map(({ mode, label, key, icon: Icon }) => {
              const on = viewMode === mode;
              return (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={on}
                  title={`${label} (${key})`}
                  onClick={() => setViewMode(mode)}
                  className={`inline-flex h-7 items-center gap-1.5 rounded-[2px] px-2 text-[12px] ${FOCUS_RING} ${
                    on ? "bg-control text-ink-primary" : "text-ink-secondary hover:text-ink-primary"
                  }`}
                >
                  <Icon size={13} />
                  {label}
                  <span className="exif-mono text-[10px] text-ink-muted">{key}</span>
                </button>
              );
            })}
          </div>
        </div>

        <form role="search" onSubmit={onSubmit} className="flex max-w-md min-w-0 flex-1 items-center gap-2">
          <div className="flex h-8 min-w-0 flex-1 items-center gap-2 rounded-[3px] border border-hairline bg-stage px-2 focus-within:border-hairline-strong">
            <Search size={14} className="shrink-0 text-ink-muted" />
            <input
              ref={searchInputRef}
              type="search"
              aria-label="语义搜索"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder="语义搜索：如“海边逆光人像” / sunset portrait  ( / )"
              className="min-w-0 flex-1 bg-transparent text-[12px] text-ink-primary placeholder:text-ink-muted focus:outline-none"
            />
            {searchLoading && (
              <LoaderCircle size={13} aria-label="搜索中" className="shrink-0 animate-spin text-ink-secondary" />
            )}
            {(searchQuery || searchResults !== null) && (
              <button
                type="button"
                aria-label="清除搜索"
                title="清除搜索"
                onClick={onClear}
                className={`shrink-0 rounded-[2px] p-0.5 text-ink-muted hover:text-ink-primary ${FOCUS_RING}`}
              >
                <X size={13} />
              </button>
            )}
          </div>
          {searchError && (
            <span
              role="alert"
              title={searchError}
              className="max-w-[140px] shrink-0 truncate rounded-[2px] border border-reject-hard/40 px-1.5 text-[11px] leading-5 text-reject-hard"
            >
              搜索失败：{searchError}
            </span>
          )}
        </form>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            title="手动扫描与实时任务"
            onClick={() => setJobsDrawerOpen(true)}
            className={`${ICON_BUTTON} ${ICON_IDLE}`}
          >
            {activeJobs.count > 0 ? <Activity size={14} /> : <ScanSearch size={14} />}
            扫描 / 任务
            {activeJobs.count > 0 && (
              <span
                data-testid="jobs-active-count"
                title={activeJobs.pct !== null ? `进行中 ${activeJobs.count} 个 · ${activeJobs.pct}%` : `进行中 ${activeJobs.count} 个`}
                className="exif-mono rounded-[2px] bg-pick/20 px-1 text-[10px] leading-4 text-pick"
              >
                {activeJobs.count}
                {activeJobs.pct !== null && ` · ${activeJobs.pct}%`}
              </span>
            )}
          </button>
          <button
            type="button"
            title={`已标废 ${counts.userRejected} 张 · Lightroom 待同步 ${pendingLrRejects.length} 张`}
            onClick={() => setCleanupDrawerOpen(true)}
            className={`${ICON_BUTTON} ${ICON_IDLE}`}
          >
            <Trash2 size={14} />
            清理 / 同步
            <ArrowUpRight size={12} className="text-ink-muted" />
            {cleanupCount > 0 && (
              <span
                data-testid="cleanup-count"
                className="exif-mono rounded-[2px] bg-reject-hard/20 px-1 text-[10px] leading-4 text-reject-hard"
              >
                {cleanupCount}
              </span>
            )}
          </button>
          <button
            type="button"
            aria-label="键盘快捷键"
            title="键盘快捷键 (?)"
            onClick={() => setShortcutsModalOpen(true)}
            className={`${ICON_BUTTON} ${ICON_IDLE}`}
          >
            <Keyboard size={15} />
          </button>
          <button
            type="button"
            aria-label="检视栏"
            aria-pressed={rightRailOpen}
            title="检视栏"
            onClick={toggleRightRail}
            className={`${ICON_BUTTON} ${rightRailOpen ? ICON_ACTIVE : ICON_IDLE}`}
          >
            <PanelRight size={15} />
          </button>
        </div>
      </div>

      {/* row 2: filters and scale */}
      <div className="flex h-[34px] items-center justify-between gap-3 border-t border-hairline bg-stage/70 px-3">
        <div role="group" aria-label="筛选" className="darkroom-scroll flex min-w-0 items-center gap-1 overflow-x-auto">
          {FILTER_PRESETS.map((f) => {
            const on = filterPreset === f.id;
            const dot = PRESET_DOT[f.id];
            return (
              <button
                key={f.id}
                type="button"
                aria-pressed={on}
                data-testid={`filter-${f.id}`}
                onClick={() => setFilterPreset(f.id)}
                className={`inline-flex h-6 shrink-0 items-center gap-1.5 rounded-[3px] border px-2 text-[11px] ${FOCUS_RING} ${
                  on
                    ? "border-hairline-strong bg-control text-ink-primary"
                    : "border-transparent text-ink-secondary hover:text-ink-primary"
                }`}
              >
                {dot && <span aria-hidden="true" className={`h-1.5 w-1.5 rounded-full ${dot}`} />}
                {f.label}
                <span className="exif-mono tabular-nums text-ink-muted">{PRESET_COUNT[f.id](counts)}</span>
              </button>
            );
          })}
        </div>

        <div className="flex shrink-0 items-center gap-3">
          <span data-testid="result-count" className="exif-mono text-[11px] text-ink-secondary">
            {searchResults !== null
              ? `搜索命中 ${visiblePhotos.length} 张`
              : `显示 ${visiblePhotos.length} / ${photos.length}${hasMorePhotos ? "+" : ""} 张`}
          </span>
          <button
            type="button"
            title="跳到下一张建议删除或疑似复核的照片 (N)"
            onClick={() => jumpNextActionable()}
            className={`inline-flex h-6 items-center gap-1 rounded-[3px] border border-hairline px-2 text-[11px] text-ink-secondary hover:bg-control-hover hover:text-ink-primary ${FOCUS_RING}`}
          >
            <SkipForward size={12} />
            下一张待复核
          </button>
          {viewMode === "grid" && (
            <label className="flex items-center gap-1.5 text-[11px] text-ink-muted">
              <LayoutGrid size={12} />
              <input
                type="range"
                aria-label="缩略图大小"
                min={THUMB_SIZE_MIN}
                max={THUMB_SIZE_MAX}
                step={4}
                value={thumbSize}
                onChange={(e) => setThumbSize(Number(e.target.value))}
                className="h-1 w-24 accent-[#9a9aa0]"
              />
              <span className="exif-mono w-8 text-right tabular-nums">{thumbSize}</span>
            </label>
          )}
        </div>
      </div>
    </header>
  );
}
