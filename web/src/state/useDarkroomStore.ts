/**
 * The light table's state: shoots, the photo page of the selected shoot, search, view modes,
 * filters, the active photo, optimistic marks and every workflow action against
 * rawselect-server. `useDarkroomStore()` owns the state; mount it once through
 * `DarkroomProvider` and read it anywhere below with `useDarkroom()`.
 */
import {
  createContext,
  createElement,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import * as api from "../api/client";
import { ApiError } from "../api/client";
import {
  CATEGORY_META,
  CATEGORY_ORDER,
  type JobEvent,
  type JobRecord,
  type LrPendingReject,
  type MarkRequest,
  type PhotoView,
  type ScanRequest,
  type ScanResponse,
  type SceneCategory,
  type SearchPhotoItem,
  type ShootOptionsResponse,
  type ShootSummary,
  type TrashMovedPair,
} from "../api/types";
import { DEFAULT_PEAKING_OPACITY, type PeakingConfig } from "../lib/focusPeaking";

// ---------------------------------------------------------------------------
// types and constants
// ---------------------------------------------------------------------------

export type ViewMode = "grid" | "loupe" | "compare";
export type CompareCount = 2 | 4;
export type FilterPreset =
  | "all"
  | "deletable"
  | "suspect"
  | "burst_dup"
  | "picked"
  | "rejected"
  | "companion"
  | "redundant_pair";

export interface FilterPresetMeta {
  id: FilterPreset;
  label: string;
  matches: (p: PhotoView) => boolean;
}

export const FILTER_PRESETS: readonly FilterPresetMeta[] = [
  { id: "all", label: "全部", matches: () => true },
  { id: "deletable", label: "建议删除", matches: (p) => p.deletable },
  { id: "suspect", label: "疑似复核", matches: (p) => p.tier === "review_suspect" },
  { id: "burst_dup", label: "连拍次优", matches: (p) => p.tier === "reject_dup" },
  { id: "picked", label: "已保留", matches: (p) => p.user_pick === 1 },
  { id: "rejected", label: "已标废", matches: (p) => p.user_pick === -1 },
  { id: "companion", label: "伴生非RAW", matches: (p) => p.has_companion_non_raw },
  { id: "redundant_pair", label: "ARW+DNG冗余", matches: (p) => p.has_redundant_arw_dng_pair },
];

const FILTER_BY_ID = new Map(FILTER_PRESETS.map((f) => [f.id, f]));

export function matchesFilterPreset(p: PhotoView, preset: FilterPreset): boolean {
  return (FILTER_BY_ID.get(preset)?.matches ?? (() => true))(p);
}

export interface TrashUndoEntry {
  id: string;
  photoId: number | null;
  label: string;
  /** The moves as the server made them; restoring sends back each `rel_path`. */
  moved: TrashMovedPair[];
  createdAt: number;
}

export type ToastKind = "info" | "success" | "error";

export interface ToastMessage {
  id: string;
  kind: ToastKind;
  text: string;
  detail?: string;
  /** A trash move the toast can undo with restoreTrashEntry. */
  undoEntryId?: string;
  createdAt: number;
}

export interface ToastInput {
  kind?: ToastKind;
  text: string;
  detail?: string;
  undoEntryId?: string;
  /** Default TOAST_DURATION_MS; 0 keeps the toast until dismissed. */
  durationMs?: number;
}

export interface ShootTierCounts {
  total: number;
  keep: number;
  review_suspect: number;
  reject_dup: number;
  reject_hard: number;
  deletable: number;
  userPicked: number;
  userRejected: number;
  companionCount: number;
  redundantPairCount: number;
}

export const PHOTO_PAGE_SIZE = 400;
export const SEARCH_LIMIT = 80;
export const JOBS_LIMIT = 200;
export const TOAST_DURATION_MS = 4200;
export const THUMB_SIZE_MIN = 140;
export const THUMB_SIZE_MAX = 320;
export const THUMB_SIZE_DEFAULT = 212;
export const DEFAULT_PEAKING: PeakingConfig = {
  enabled: false,
  color: "red",
  sensitivity: 55,
  opacity: DEFAULT_PEAKING_OPACITY,
};

/** The server's page cap: a silent reload refetches at most this many photos at once. */
const PHOTO_RELOAD_MAX = 1000;
const SSE_REFRESH_DEBOUNCE_MS = 500;

export interface DarkroomStore {
  // shoots
  shoots: ShootSummary[];
  shootsLoading: boolean;
  shootsError: string | null;
  /** null = 全部场次. */
  selectedShoot: string | null;
  setSelectedShoot: (shoot: string | null) => void;
  shootOptions: ShootOptionsResponse | null;

  // photos of the selected shoot
  photos: PhotoView[];
  photosLoading: boolean;
  photosError: string | null;
  hasMorePhotos: boolean;
  loadMorePhotos: () => Promise<void>;
  reloadPhotos: () => Promise<void>;

  // jobs, SSE and the Lightroom queue
  jobs: JobRecord[];
  liveJobEvents: Readonly<Record<string, JobEvent>>;
  sseConnected: boolean;
  pendingLrRejects: LrPendingReject[];

  // view
  viewMode: ViewMode;
  setViewMode: (mode: ViewMode) => void;
  compareCount: CompareCount;
  setCompareCount: (n: CompareCount) => void;
  thumbSize: number;
  setThumbSize: (px: number) => void;
  loupeZoom1to1: boolean;
  setLoupeZoom1to1: (on: boolean) => void;
  toggleLoupeZoom: () => void;
  peaking: PeakingConfig;
  setPeaking: (patch: Partial<PeakingConfig>) => void;
  togglePeaking: () => void;
  leftRailOpen: boolean;
  setLeftRailOpen: (open: boolean) => void;
  toggleLeftRail: () => void;
  rightRailOpen: boolean;
  setRightRailOpen: (open: boolean) => void;
  toggleRightRail: () => void;
  zenMode: boolean;
  toggleZenMode: () => void;
  /** The HDR Studio of the loupe; true only in the loupe with an active photo. */
  hdrStudioOpen: boolean;
  setHdrStudioOpen: (open: boolean) => void;
  toggleHdrStudio: () => void;
  /** The SDR / HDR split compare on the HDR Studio stage. */
  hdrSplitCompare: boolean;
  setHdrSplitCompare: (on: boolean) => void;
  toggleHdrSplitCompare: () => void;

  // filter and search
  filterPreset: FilterPreset;
  setFilterPreset: (preset: FilterPreset) => void;
  searchQuery: string;
  searchResults: SearchPhotoItem[] | null;
  searchLoading: boolean;
  searchError: string | null;
  runSearch: (query: string) => Promise<void>;
  clearSearch: () => void;

  // derived
  visiblePhotos: PhotoView[];
  activePhotoId: number | null;
  activePhoto: PhotoView | null;
  activeIndex: number;
  setActivePhotoId: (id: number | null) => void;
  comparePhotos: PhotoView[];
  counts: ShootTierCounts;

  // actions
  markPhoto: (photoId: number, patch: MarkRequest) => Promise<boolean>;
  acceptSuggestion: (photoId: number) => Promise<boolean>;
  stepPhoto: (delta: number) => void;
  jumpNextActionable: () => boolean;
  toggleIgnoreEyes: () => Promise<void>;
  setSceneCategory: (photoId: number, category?: SceneCategory) => Promise<void>;
  triggerScan: (req: ScanRequest) => Promise<ScanResponse | null>;
  cancelJob: (jobId: string) => Promise<void>;
  cancelQueuedJobs: () => Promise<void>;
  moveFilesToTrash: (photoId: number | null, relPaths: string[], label: string) => Promise<boolean>;
  trashUndoStack: TrashUndoEntry[];
  restoreTrashEntry: (entryId: string) => Promise<boolean>;
  enqueueLrRejects: (photoIds: number[]) => Promise<void>;
  refreshAll: () => Promise<void>;

  // drawers and modals
  jobsDrawerOpen: boolean;
  setJobsDrawerOpen: (open: boolean) => void;
  cleanupDrawerOpen: boolean;
  setCleanupDrawerOpen: (open: boolean) => void;
  shortcutsModalOpen: boolean;
  setShortcutsModalOpen: (open: boolean) => void;

  // toasts
  toasts: ToastMessage[];
  pushToast: (toast: ToastInput) => string;
  dismissToast: (id: string) => void;
}

// ---------------------------------------------------------------------------
// pure helpers
// ---------------------------------------------------------------------------

export function errorText(e: unknown): string {
  if (e instanceof ApiError) return e.detail;
  if (e instanceof Error) return e.message;
  return String(e);
}

export function clampThumbSize(px: number): number {
  if (!Number.isFinite(px)) return THUMB_SIZE_DEFAULT;
  return Math.round(Math.min(THUMB_SIZE_MAX, Math.max(THUMB_SIZE_MIN, px)));
}

export function computeTierCounts(photos: readonly PhotoView[]): ShootTierCounts {
  const c: ShootTierCounts = {
    total: photos.length,
    keep: 0,
    review_suspect: 0,
    reject_dup: 0,
    reject_hard: 0,
    deletable: 0,
    userPicked: 0,
    userRejected: 0,
    companionCount: 0,
    redundantPairCount: 0,
  };
  for (const p of photos) {
    if (p.tier) c[p.tier] += 1;
    if (p.deletable) c.deletable += 1;
    if (p.user_pick === 1) c.userPicked += 1;
    else if (p.user_pick === -1) c.userRejected += 1;
    if (p.has_companion_non_raw) c.companionCount += 1;
    if (p.has_redundant_arw_dng_pair) c.redundantPairCount += 1;
  }
  return c;
}

/** Undecided frames the model flagged: the ones a quick pass must look at. */
export function isActionable(p: PhotoView): boolean {
  return p.user_pick === 0 && (p.deletable || p.tier === "review_suspect");
}

/**
 * Up to `count` photos to compare with the active one: its burst group first, then its scene,
 * then plain neighbours, each nearest-first (the next frame before the previous one). The active
 * photo comes first; the rest keep their order in `visible`.
 */
export function selectComparePhotos(
  visible: readonly PhotoView[],
  activeIndex: number,
  count: number,
): PhotoView[] {
  const anchor = visible[activeIndex];
  if (!anchor || count < 1) return [];
  const byDistance: number[] = [];
  for (let d = 1; d < visible.length; d += 1) {
    if (activeIndex + d < visible.length) byDistance.push(activeIndex + d);
    if (activeIndex - d >= 0) byDistance.push(activeIndex - d);
  }
  const picked = new Set<number>([activeIndex]);
  const tiers: ((p: PhotoView) => boolean)[] = [
    (p) => anchor.group_id != null && p.group_id === anchor.group_id,
    (p) => anchor.scene_id != null && p.scene_id === anchor.scene_id,
    () => true,
  ];
  for (const accept of tiers) {
    for (const i of byDistance) {
      if (picked.size >= count) break;
      if (!picked.has(i) && accept(visible[i]!)) picked.add(i);
    }
  }
  const rest = [...picked].filter((i) => i !== activeIndex).sort((a, b) => a - b);
  return [anchor, ...rest.map((i) => visible[i]!)];
}

function nextCategory(current: SceneCategory | null): SceneCategory {
  const i = current ? CATEGORY_ORDER.indexOf(current) : -1;
  return CATEGORY_ORDER[(i + 1) % CATEGORY_ORDER.length]!;
}

function patchList<T extends PhotoView>(list: T[], id: number, patch: Partial<PhotoView>): T[] {
  const i = list.findIndex((p) => p.id === id);
  if (i < 0) return list;
  const next = list.slice();
  next[i] = { ...list[i]!, ...patch };
  return next;
}

function mergePhotoPages(current: PhotoView[], page: PhotoView[]): PhotoView[] {
  const seen = new Set(current.map((p) => p.id));
  return [...current, ...page.filter((p) => !seen.has(p.id))];
}

let idSeq = 0;
function newId(prefix: string): string {
  idSeq += 1;
  return `${prefix}-${Date.now().toString(36)}-${idSeq}`;
}

/** The latest value, readable from callbacks without re-creating them. */
function useLatest<T>(value: T) {
  const ref = useRef(value);
  useLayoutEffect(() => {
    ref.current = value;
  });
  return ref;
}

// ---------------------------------------------------------------------------
// the hook
// ---------------------------------------------------------------------------

export function useDarkroomStore(): DarkroomStore {
  // -- toasts ------------------------------------------------------------------------
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastTimers = useRef(new Map<string, ReturnType<typeof setTimeout>>());
  const toastsRef = useLatest(toasts);

  const dismissToast = useCallback((id: string) => {
    const t = toastTimers.current.get(id);
    if (t !== undefined) clearTimeout(t);
    toastTimers.current.delete(id);
    setToasts((ts) => ts.filter((x) => x.id !== id));
  }, []);

  const pushToast = useCallback(
    (input: ToastInput): string => {
      const id = newId("toast");
      const toast: ToastMessage = {
        id,
        kind: input.kind ?? "info",
        text: input.text,
        createdAt: Date.now(),
        ...(input.detail !== undefined ? { detail: input.detail } : {}),
        ...(input.undoEntryId !== undefined ? { undoEntryId: input.undoEntryId } : {}),
      };
      setToasts((ts) => [...ts, toast]);
      const ms = input.durationMs ?? TOAST_DURATION_MS;
      if (ms > 0) toastTimers.current.set(id, setTimeout(() => dismissToast(id), ms));
      return id;
    },
    [dismissToast],
  );

  useEffect(() => {
    const timers = toastTimers.current;
    return () => {
      for (const t of timers.values()) clearTimeout(t);
      timers.clear();
    };
  }, []);

  // -- shoots --------------------------------------------------------------------------
  const [shoots, setShoots] = useState<ShootSummary[]>([]);
  const [shootsLoading, setShootsLoading] = useState(false);
  const [shootsError, setShootsError] = useState<string | null>(null);
  const [selectedShoot, setSelectedShootState] = useState<string | null>(null);
  /** False until the first shoot list decided the initial selection. */
  const [shootResolved, setShootResolved] = useState(false);
  const shootResolvedRef = useLatest(shootResolved);
  const [shootOptions, setShootOptions] = useState<ShootOptionsResponse | null>(null);

  const loadShoots = useCallback(async () => {
    setShootsLoading(true);
    try {
      const list = await api.listShoots();
      setShoots(list);
      setShootsError(null);
      if (!shootResolvedRef.current) {
        setSelectedShootState(list[0]?.shoot ?? null);
        setShootResolved(true);
      }
    } catch (e) {
      setShootsError(errorText(e));
      if (!shootResolvedRef.current) setShootResolved(true);
    } finally {
      setShootsLoading(false);
    }
  }, [shootResolvedRef]);

  // -- photos --------------------------------------------------------------------------
  const [photos, setPhotos] = useState<PhotoView[]>([]);
  const [photosLoading, setPhotosLoading] = useState(false);
  const [photosError, setPhotosError] = useState<string | null>(null);
  const [nextOffset, setNextOffset] = useState<number | null>(null);
  /** Bumped by every fresh load; a response from an older generation is dropped. */
  const photosGen = useRef(0);
  const photosRef = useLatest(photos);
  const selectedShootRef = useLatest(selectedShoot);
  const nextOffsetRef = useLatest(nextOffset);
  const loadingMoreRef = useRef(false);

  /** Fetch the first `limit` photos of the selected shoot, replacing the list in one go. */
  const loadPhotoRange = useCallback(async (limit: number) => {
    const gen = ++photosGen.current;
    const shoot = selectedShootRef.current;
    setPhotosLoading(true);
    try {
      const res = await api.listPhotos({ shoot, limit, offset: 0 });
      if (gen !== photosGen.current) return;
      setPhotos(res.items);
      setNextOffset(res.next_offset);
      setPhotosError(null);
    } catch (e) {
      if (gen !== photosGen.current) return;
      setPhotosError(errorText(e));
    } finally {
      if (gen === photosGen.current) setPhotosLoading(false);
    }
  }, [selectedShootRef]);

  /** Refetch the loaded range of the selected shoot without blanking the grid. */
  const reloadPhotos = useCallback(
    () =>
      loadPhotoRange(
        Math.min(PHOTO_RELOAD_MAX, Math.max(PHOTO_PAGE_SIZE, photosRef.current.length)),
      ),
    [loadPhotoRange, photosRef],
  );

  const loadMorePhotos = useCallback(async () => {
    const offset = nextOffsetRef.current;
    if (offset === null || loadingMoreRef.current) return;
    const gen = photosGen.current;
    loadingMoreRef.current = true;
    setPhotosLoading(true);
    try {
      const res = await api.listPhotos({
        shoot: selectedShootRef.current,
        limit: PHOTO_PAGE_SIZE,
        offset,
      });
      if (gen !== photosGen.current) return;
      setPhotos((cur) => mergePhotoPages(cur, res.items));
      setNextOffset(res.next_offset);
      setPhotosError(null);
    } catch (e) {
      if (gen === photosGen.current) setPhotosError(errorText(e));
    } finally {
      loadingMoreRef.current = false;
      if (gen === photosGen.current) setPhotosLoading(false);
    }
  }, [nextOffsetRef, selectedShootRef]);

  // -- search --------------------------------------------------------------------------
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<SearchPhotoItem[] | null>(null);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const searchGen = useRef(0);
  const searchResultsRef = useLatest(searchResults);

  const clearSearch = useCallback(() => {
    searchGen.current += 1;
    setSearchQuery("");
    setSearchResults(null);
    setSearchError(null);
    setSearchLoading(false);
  }, []);

  const runSearch = useCallback(
    async (query: string) => {
      const q = query.trim();
      if (!q) {
        clearSearch();
        return;
      }
      const gen = ++searchGen.current;
      setSearchQuery(q);
      setSearchLoading(true);
      setSearchError(null);
      try {
        const res = await api.searchPhotos({
          q,
          shoot: selectedShootRef.current,
          limit: SEARCH_LIMIT,
        });
        if (gen !== searchGen.current) return;
        setSearchResults(res.items);
      } catch (e) {
        if (gen !== searchGen.current) return;
        setSearchResults(null);
        setSearchError(errorText(e));
      } finally {
        if (gen === searchGen.current) setSearchLoading(false);
      }
    },
    [clearSearch, selectedShootRef],
  );

  // a new shoot: fresh photo list and options; results of a search in another shoot go
  useEffect(() => {
    if (!shootResolved) return;
    photosGen.current += 1;
    loadingMoreRef.current = false;
    setPhotos([]);
    setNextOffset(null);
    setPhotosError(null);
    clearSearch();
    void loadPhotoRange(PHOTO_PAGE_SIZE);

    if (selectedShoot === null) {
      setShootOptions(null);
      return;
    }
    let alive = true;
    api
      .getShootOptions(selectedShoot)
      .then((opts) => {
        if (alive) setShootOptions(opts);
      })
      .catch(() => {
        // 404 before the shoot's first cull: there are no options to show yet
        if (alive) setShootOptions(null);
      });
    return () => {
      alive = false;
    };
  }, [selectedShoot, shootResolved, loadPhotoRange, clearSearch]);

  const setSelectedShoot = useCallback((shoot: string | null) => {
    setShootResolved(true);
    setSelectedShootState(shoot);
  }, []);

  // -- jobs, SSE, Lightroom queue ---------------------------------------------------------
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [liveJobEvents, setLiveJobEvents] = useState<Record<string, JobEvent>>({});
  const [sseConnected, setSseConnected] = useState(false);
  const [pendingLrRejects, setPendingLrRejects] = useState<LrPendingReject[]>([]);
  const jobsRef = useLatest(jobs);
  const refreshedUnknownRef = useRef<Set<string>>(new Set());

  const loadJobs = useCallback(async () => {
    try {
      const nextJobs = await api.listJobs(JOBS_LIMIT);
      setJobs(nextJobs);
      const terminalIds = new Set<string>();
      for (const j of nextJobs) {
        if (j.status === "done" || j.status === "failed" || j.status === "cancelled") {
          terminalIds.add(j.id);
        }
      }
      if (terminalIds.size > 0) {
        setLiveJobEvents((cur) => {
          let next: Record<string, JobEvent> | null = null;
          for (const id of Object.keys(cur)) {
            if (terminalIds.has(id)) {
              if (!next) next = { ...cur };
              delete next[id];
            }
          }
          return next ?? cur;
        });
      }
    } catch {
      // the jobs drawer keeps its last list; the SSE dot shows whether the server is there
    }
  }, []);

  const loadPendingLrRejects = useCallback(async () => {
    try {
      setPendingLrRejects(await api.listPendingLrRejects());
    } catch {
      // as above
    }
  }, []);

  useEffect(() => {
    void loadShoots();
    void loadJobs();
    void loadPendingLrRejects();
  }, [loadShoots, loadJobs, loadPendingLrRejects]);

  const refreshTimers = useRef<{ jobs?: ReturnType<typeof setTimeout>; data?: ReturnType<typeof setTimeout> }>({});
  const loadShootsRef = useLatest(loadShoots);
  const reloadPhotosRef = useLatest(reloadPhotos);

  useEffect(() => {
    const timers = refreshTimers.current;
    const schedule = (key: "jobs" | "data", fn: () => void) => {
      if (timers[key] !== undefined) clearTimeout(timers[key]);
      timers[key] = setTimeout(() => {
        timers[key] = undefined;
        fn();
      }, SSE_REFRESH_DEBOUNCE_MS);
    };
    const unsubscribe = api.subscribeJobEvents((ev) => {
      setLiveJobEvents((cur) => ({ ...cur, [ev.job_id]: ev }));
      const terminal = ev.job_status === "done" || ev.job_status === "failed";
      const known = jobsRef.current.some((j) => j.id === ev.job_id);
      if (terminal || ev.job_status === "cancelled") {
        refreshedUnknownRef.current.delete(`${ev.job_id}:queued`);
        refreshedUnknownRef.current.delete(`${ev.job_id}:running`);
        schedule("jobs", () => void loadJobs());
      } else if (!known) {
        const unknownKey = `${ev.job_id}:${ev.job_status}`;
        if (!refreshedUnknownRef.current.has(unknownKey)) {
          if (refreshedUnknownRef.current.size > 1000) {
            refreshedUnknownRef.current.clear();
          }
          refreshedUnknownRef.current.add(unknownKey);
          schedule("jobs", () => void loadJobs());
        }
      }
      if (terminal) {
        schedule("data", () => {
          void loadShootsRef.current();
          void reloadPhotosRef.current();
        });
      }
    }, setSseConnected);
    return () => {
      unsubscribe();
      if (timers.jobs !== undefined) clearTimeout(timers.jobs);
      if (timers.data !== undefined) clearTimeout(timers.data);
      timers.jobs = timers.data = undefined;
    };
  }, [jobsRef, loadJobs, loadShootsRef, reloadPhotosRef]);

  // -- view ----------------------------------------------------------------------------
  const [viewMode, setViewMode] = useState<ViewMode>("grid");
  const [compareCount, setCompareCount] = useState<CompareCount>(2);
  const [thumbSize, setThumbSizeState] = useState(THUMB_SIZE_DEFAULT);
  const [loupeZoom1to1, setLoupeZoom1to1] = useState(false);
  const [peaking, setPeakingState] = useState<PeakingConfig>(DEFAULT_PEAKING);
  const [leftRailOpen, setLeftRailOpenState] = useState(true);
  const [rightRailOpen, setRightRailOpenState] = useState(true);
  const [zenMode, setZenMode] = useState(false);
  const railsBeforeZen = useRef({ left: true, right: true });
  const leftRailRef = useLatest(leftRailOpen);
  const rightRailRef = useLatest(rightRailOpen);
  const zenRef = useLatest(zenMode);

  const setThumbSize = useCallback((px: number) => setThumbSizeState(clampThumbSize(px)), []);
  const toggleLoupeZoom = useCallback(() => setLoupeZoom1to1((z) => !z), []);
  const setPeaking = useCallback(
    (patch: Partial<PeakingConfig>) => setPeakingState((p) => ({ ...p, ...patch })),
    [],
  );
  const togglePeaking = useCallback(
    () => setPeakingState((p) => ({ ...p, enabled: !p.enabled })),
    [],
  );

  // opening a rail by hand ends zen mode
  const setLeftRailOpen = useCallback((open: boolean) => {
    setLeftRailOpenState(open);
    if (open) setZenMode(false);
  }, []);
  const setRightRailOpen = useCallback((open: boolean) => {
    setRightRailOpenState(open);
    if (open) setZenMode(false);
  }, []);
  const toggleLeftRail = useCallback(
    () => setLeftRailOpen(!leftRailRef.current),
    [setLeftRailOpen, leftRailRef],
  );
  const toggleRightRail = useCallback(
    () => setRightRailOpen(!rightRailRef.current),
    [setRightRailOpen, rightRailRef],
  );

  const toggleZenMode = useCallback(() => {
    if (zenRef.current) {
      setLeftRailOpenState(railsBeforeZen.current.left);
      setRightRailOpenState(railsBeforeZen.current.right);
      setZenMode(false);
    } else {
      railsBeforeZen.current = { left: leftRailRef.current, right: rightRailRef.current };
      setLeftRailOpenState(false);
      setRightRailOpenState(false);
      setZenMode(true);
    }
  }, [zenRef, leftRailRef, rightRailRef]);

  // -- filter, derived selection ----------------------------------------------------------
  const [filterPreset, setFilterPreset] = useState<FilterPreset>("all");

  const visiblePhotos = useMemo<PhotoView[]>(() => {
    const source: PhotoView[] = searchResults ?? photos;
    if (filterPreset === "all") return source;
    return source.filter((p) => matchesFilterPreset(p, filterPreset));
  }, [searchResults, photos, filterPreset]);

  const [activePhotoId, setActivePhotoIdState] = useState<number | null>(null);
  /** Where the active photo was last seen; when it leaves the list the nearest one takes over. */
  const lastActiveIndex = useRef(0);

  const activeIndex = useMemo(() => {
    if (!visiblePhotos.length) return -1;
    if (activePhotoId !== null) {
      const i = visiblePhotos.findIndex((p) => p.id === activePhotoId);
      if (i >= 0) return i;
    }
    return Math.min(Math.max(lastActiveIndex.current, 0), visiblePhotos.length - 1);
  }, [visiblePhotos, activePhotoId]);

  const activePhoto = activeIndex >= 0 ? (visiblePhotos[activeIndex] ?? null) : null;

  useEffect(() => {
    if (activeIndex < 0) return;
    lastActiveIndex.current = activeIndex;
    const id = visiblePhotos[activeIndex]?.id ?? null;
    if (id !== null && id !== activePhotoId) setActivePhotoIdState(id);
  }, [activeIndex, visiblePhotos, activePhotoId]);

  const setActivePhotoId = useCallback((id: number | null) => setActivePhotoIdState(id), []);

  const comparePhotos = useMemo(
    () => selectComparePhotos(visiblePhotos, activeIndex, compareCount),
    [visiblePhotos, activeIndex, compareCount],
  );

  const counts = useMemo(() => computeTierCounts(photos), [photos]);

  useEffect(() => {
    if ((viewMode === "loupe" || viewMode === "compare") && activeIndex >= 0) {
      api.prefetchPhotoNeighbors(visiblePhotos, activeIndex);
    }
  }, [viewMode, visiblePhotos, activeIndex]);

  const visibleRef = useLatest(visiblePhotos);
  const activeIndexRef = useLatest(activeIndex);

  // -- HDR Studio ------------------------------------------------------------------------
  const [hdrStudioRequested, setHdrStudioRequested] = useState(false);
  const [hdrSplitCompare, setHdrSplitCompare] = useState(false);
  const hasActivePhoto = activePhoto !== null;
  // the studio lives in the loupe on the active photo and nowhere else
  const hdrStudioOpen = hdrStudioRequested && viewMode === "loupe" && hasActivePhoto;
  const hdrStudioOpenRef = useLatest(hdrStudioOpen);

  // leaving the loupe (or losing the photo) closes it for good, not just out of sight
  useEffect(() => {
    if (hdrStudioRequested && (viewMode !== "loupe" || !hasActivePhoto)) setHdrStudioRequested(false);
  }, [hdrStudioRequested, viewMode, hasActivePhoto]);

  const setHdrStudioOpen = useCallback(
    (open: boolean) => {
      if (!open) {
        setHdrStudioRequested(false);
        return;
      }
      if (activeIndexRef.current < 0) return;
      // the studio shows the whole frame: it opens from any view and never on the 1:1 crop
      setViewMode("loupe");
      setLoupeZoom1to1(false);
      setHdrStudioRequested(true);
    },
    [activeIndexRef],
  );
  const toggleHdrStudio = useCallback(
    () => setHdrStudioOpen(!hdrStudioOpenRef.current),
    [setHdrStudioOpen, hdrStudioOpenRef],
  );
  const toggleHdrSplitCompare = useCallback(() => setHdrSplitCompare((on) => !on), []);

  const stepPhoto = useCallback(
    (delta: number) => {
      const list = visibleRef.current;
      if (!list.length) return;
      const from = activeIndexRef.current;
      const to = from < 0 ? 0 : Math.min(list.length - 1, Math.max(0, from + Math.trunc(delta)));
      setActivePhotoIdState(list[to]!.id);
    },
    [visibleRef, activeIndexRef],
  );

  const jumpNextActionable = useCallback((): boolean => {
    const list = visibleRef.current;
    const n = list.length;
    if (!n) return false;
    const from = activeIndexRef.current;
    for (let k = 1; k <= n; k += 1) {
      const i = (((from + k) % n) + n) % n;
      if (isActionable(list[i]!)) {
        setActivePhotoIdState(list[i]!.id);
        return true;
      }
    }
    pushToast({ kind: "info", text: "没有待处理的建议删除或疑似复核照片" });
    return false;
  }, [visibleRef, activeIndexRef, pushToast]);

  // -- marks ---------------------------------------------------------------------------
  const markSeq = useRef(new Map<number, number>());

  const patchPhoto = useCallback((id: number, patch: Partial<PhotoView>) => {
    setPhotos((list) => patchList(list, id, patch));
    setSearchResults((list) => (list ? patchList(list, id, patch) : list));
  }, []);

  const findPhoto = useCallback(
    (id: number): PhotoView | undefined =>
      photosRef.current.find((p) => p.id === id) ??
      searchResultsRef.current?.find((p) => p.id === id),
    [photosRef, searchResultsRef],
  );

  const markPhoto = useCallback(
    async (photoId: number, patch: MarkRequest): Promise<boolean> => {
      const optimistic: Partial<PhotoView> = {};
      if (patch.user_pick != null) optimistic.user_pick = patch.user_pick;
      if (patch.user_stars != null) {
        optimistic.user_stars = patch.user_stars === 0 ? null : patch.user_stars;
      }
      if (patch.accepted_suggestion != null) {
        optimistic.accepted_suggestion = patch.accepted_suggestion;
      } else if (patch.user_pick != null) {
        optimistic.accepted_suggestion = false;
      }
      if (!Object.keys(optimistic).length) return false;

      const before = findPhoto(photoId);
      const seq = (markSeq.current.get(photoId) ?? 0) + 1;
      markSeq.current.set(photoId, seq);
      patchPhoto(photoId, optimistic);
      try {
        const res = await api.markPhoto(photoId, patch);
        if (markSeq.current.get(photoId) === seq) {
          patchPhoto(photoId, {
            user_pick: res.user_pick,
            user_stars: res.user_stars,
            accepted_suggestion: res.accepted_suggestion,
          });
        }
        if (res.user_pick !== -1) {
          setPendingLrRejects((list) =>
            list.some((r) => r.photo_id === photoId) ? list.filter((r) => r.photo_id !== photoId) : list,
          );
        }
        return true;
      } catch (e) {
        // only the newest mark of a photo may roll it back
        if (before && markSeq.current.get(photoId) === seq) {
          patchPhoto(photoId, {
            user_pick: before.user_pick,
            user_stars: before.user_stars,
            accepted_suggestion: before.accepted_suggestion,
          });
        }
        pushToast({ kind: "error", text: "标记失败，已撤回", detail: errorText(e) });
        return false;
      }
    },
    [findPhoto, patchPhoto, pushToast],
  );

  const acceptSuggestion = useCallback(
    async (photoId: number): Promise<boolean> => {
      const p = findPhoto(photoId);
      if (!p) return false;
      return markPhoto(photoId, { user_pick: p.deletable ? -1 : 1, accepted_suggestion: true });
    },
    [findPhoto, markPhoto],
  );

  // -- cull switches -------------------------------------------------------------------
  const shootOptionsRef = useLatest(shootOptions);

  const toggleIgnoreEyes = useCallback(async () => {
    const shoot = selectedShootRef.current;
    if (shoot === null) {
      pushToast({ kind: "info", text: "请先选择一个场次" });
      return;
    }
    const next = !(shootOptionsRef.current?.ignore_eyes ?? false);
    try {
      const res = await api.setShootOptions(shoot, next);
      if (selectedShootRef.current === shoot) {
        setShootOptions({ shoot: res.shoot, ignore_eyes: res.ignore_eyes, options: res.options });
      }
      await reloadPhotos();
      pushToast({
        kind: "success",
        text: res.ignore_eyes ? "已忽略闭眼规则" : "已恢复闭眼规则",
        detail: `重新初筛 ${res.counts.photos} 张 · ${res.recull_ms.toFixed(0)} ms`,
      });
    } catch (e) {
      pushToast({ kind: "error", text: "切换闭眼规则失败", detail: errorText(e) });
    }
  }, [selectedShootRef, shootOptionsRef, reloadPhotos, pushToast]);

  const setSceneCategory = useCallback(
    async (photoId: number, category?: SceneCategory) => {
      const p = findPhoto(photoId);
      if (!p || !p.scene_id) {
        pushToast({ kind: "info", text: "这张照片还没有场景（尚未初筛）" });
        return;
      }
      const next = category ?? nextCategory(p.scene_category);
      try {
        const res = await api.setSceneCategory(p.shoot, p.scene_id, next);
        await reloadPhotos();
        pushToast({
          kind: "success",
          text: `场景已设为「${CATEGORY_META[res.category].label}」`,
          detail: `${res.photos} 张 · 重新初筛 ${res.recull_ms.toFixed(0)} ms`,
        });
      } catch (e) {
        pushToast({ kind: "error", text: "设置场景类别失败", detail: errorText(e) });
      }
    },
    [findPhoto, reloadPhotos, pushToast],
  );

  // -- scan ----------------------------------------------------------------------------
  const triggerScan = useCallback(
    async (req: ScanRequest): Promise<ScanResponse | null> => {
      try {
        const res = await api.startScan(req);
        await loadJobs();
        const jobIds = res.job_ids ?? (res.job_id ? [res.job_id] : []);
        const queued = res.queued_count ?? jobIds.length;
        const skipped = res.skipped_count ?? 0;
        const modeLabel = res.mode === "ingest_only" ? "仅归档索引" : "废片初筛";
        if (queued === 0) {
          // a split scan whose folders are all done: nothing to queue is not a failure
          pushToast({
            kind: "info",
            text: skipped > 0 ? `全部 ${skipped} 个目录已处理完成，无需重复入队` : "没有可入队的目录",
            detail: `${res.target_dir ?? "全库"} · ${modeLabel}`,
          });
        } else if (queued > 1) {
          pushToast({
            kind: "success",
            text: `已按年份-日期拆分入队 ${queued} 个目录${skipped > 0 ? `（跳过 ${skipped} 个已完成）` : ""}`,
            detail: `${res.target_dir ?? "全库"} · ${modeLabel}`,
          });
        } else {
          const jobId = res.job_id ?? jobIds[0] ?? null;
          const dir = (res.split_by_shoot ? res.dirs?.[0] : undefined) ?? res.target_dir ?? "全库";
          pushToast({
            kind: "success",
            text: `已排队：${modeLabel}`,
            detail: [dir, jobId ? `任务 ${jobId.slice(0, 8)}` : null, skipped > 0 ? `跳过 ${skipped} 个已完成` : null]
              .filter(Boolean)
              .join(" · "),
          });
        }
        return res;
      } catch (e) {
        pushToast({ kind: "error", text: "提交扫描失败", detail: errorText(e) });
        return null;
      }
    },
    [loadJobs, pushToast],
  );

  /** A cancel may not come back over SSE: the last live event must not keep the job queued. */
  const markLiveCancelled = useCallback((jobIds: readonly string[]) => {
    setLiveJobEvents((cur) => {
      let next = cur;
      for (const id of jobIds) {
        const ev = cur[id];
        if (!ev || ev.job_status === "cancelled") continue;
        if (next === cur) next = { ...cur };
        next[id] = { ...ev, status: "cancelled", job_status: "cancelled" };
      }
      return next;
    });
  }, []);

  const cancelJob = useCallback(
    async (jobId: string): Promise<void> => {
      try {
        const res = await api.cancelJob(jobId);
        if (res.status === "cancelled") markLiveCancelled([jobId]);
        await loadJobs();
        if (res.status === "cancelled") {
          pushToast({
            kind: "success",
            text: "已取消排队任务",
            detail: `${res.target_dir ?? "全库"} · 任务 ${jobId.slice(0, 8)}`,
          });
        } else {
          pushToast({ kind: "info", text: "任务未取消", detail: `任务 ${jobId.slice(0, 8)} 当前状态：${res.status}` });
        }
      } catch (e) {
        await loadJobs();
        pushToast({ kind: "error", text: "取消任务失败", detail: errorText(e) });
      }
    },
    [loadJobs, markLiveCancelled, pushToast],
  );

  const cancelQueuedJobs = useCallback(async (): Promise<void> => {
    try {
      const res = await api.cancelQueuedJobs();
      markLiveCancelled(res.job_ids ?? []);
      await loadJobs();
      pushToast(
        res.cancelled_count > 0
          ? { kind: "success", text: `已取消 ${res.cancelled_count} 个排队任务` }
          : { kind: "info", text: "没有排队中的任务" },
      );
    } catch (e) {
      await loadJobs();
      pushToast({ kind: "error", text: "取消排队任务失败", detail: errorText(e) });
    }
  }, [loadJobs, markLiveCancelled, pushToast]);

  // -- trash ---------------------------------------------------------------------------
  const [trashUndoStack, setTrashUndoStack] = useState<TrashUndoEntry[]>([]);
  const trashUndoRef = useLatest(trashUndoStack);

  const moveFilesToTrash = useCallback(
    async (photoId: number | null, relPaths: string[], label: string): Promise<boolean> => {
      if (!relPaths.length) return false;
      try {
        const res = await api.moveToTrash({ photo_id: photoId, rel_paths: relPaths });
        const updated = res.photo ?? null;
        if (photoId !== null) {
          if (!updated || updated.in_trash) {
            setPhotos((list) => list.filter((p) => p.id !== photoId));
            setSearchResults((list) => (list ? list.filter((p) => p.id !== photoId) : list));
          } else {
            setPhotos((list) => list.map((p) => (p.id === photoId ? updated : p)));
            setSearchResults((list) =>
              list ? list.map((p) => (p.id === photoId ? { ...updated, score: p.score } : p)) : list,
            );
          }
        }
        const entry: TrashUndoEntry = {
          id: newId("trash"),
          photoId,
          label,
          moved: res.moved,
          createdAt: Date.now(),
        };
        setTrashUndoStack((s) => [...s, entry]);
        void loadShoots();
        pushToast({
          kind: "success",
          text: `已移入回收站：${label}`,
          detail: `${res.moved.length} 个文件`,
          undoEntryId: entry.id,
        });
        return true;
      } catch (e) {
        pushToast({ kind: "error", text: "移入回收站失败", detail: errorText(e) });
        return false;
      }
    },
    [loadShoots, pushToast],
  );

  const restoreTrashEntry = useCallback(
    async (entryId: string): Promise<boolean> => {
      const entry = trashUndoRef.current.find((t) => t.id === entryId);
      if (!entry) return false;
      try {
        const res = await api.restoreFromTrash({
          photo_id: entry.photoId,
          rel_paths: entry.moved.map((m) => m.rel_path),
        });
        setTrashUndoStack((s) => s.filter((t) => t.id !== entryId));
        for (const t of toastsRef.current) if (t.undoEntryId === entryId) dismissToast(t.id);
        await Promise.all([reloadPhotos(), loadShoots()]);
        pushToast({
          kind: "success",
          text: `已从回收站恢复：${entry.label}`,
          detail: `${res.restored.length} 个文件`,
        });
        return true;
      } catch (e) {
        pushToast({ kind: "error", text: "恢复失败", detail: errorText(e) });
        return false;
      }
    },
    [trashUndoRef, toastsRef, dismissToast, reloadPhotos, loadShoots, pushToast],
  );

  // -- Lightroom queue -------------------------------------------------------------------
  const enqueueLrRejects = useCallback(
    async (photoIds: number[]) => {
      if (!photoIds.length) return;
      try {
        const res = await api.enqueueLrRejects(photoIds);
        await loadPendingLrRejects();
        pushToast({
          kind: "success",
          text: `已加入 Lightroom 拒绝队列：${res.queued.length} 张`,
          ...(res.skipped.length
            ? { detail: `${res.skipped.length} 张跳过（库内没有可标记的 RAW / DNG）` }
            : {}),
        });
      } catch (e) {
        pushToast({ kind: "error", text: "加入 Lightroom 队列失败", detail: errorText(e) });
      }
    },
    [loadPendingLrRejects, pushToast],
  );

  const refreshAll = useCallback(async () => {
    await Promise.all([loadShoots(), reloadPhotos(), loadJobs(), loadPendingLrRejects()]);
  }, [loadShoots, reloadPhotos, loadJobs, loadPendingLrRejects]);

  // -- drawers -------------------------------------------------------------------------
  const [jobsDrawerOpen, setJobsDrawerOpen] = useState(false);
  const [cleanupDrawerOpen, setCleanupDrawerOpen] = useState(false);
  const [shortcutsModalOpen, setShortcutsModalOpen] = useState(false);

  return {
    shoots,
    shootsLoading,
    shootsError,
    selectedShoot,
    setSelectedShoot,
    shootOptions,

    photos,
    photosLoading,
    photosError,
    hasMorePhotos: nextOffset !== null,
    loadMorePhotos,
    reloadPhotos,

    jobs,
    liveJobEvents,
    sseConnected,
    pendingLrRejects,

    viewMode,
    setViewMode,
    compareCount,
    setCompareCount,
    thumbSize,
    setThumbSize,
    loupeZoom1to1,
    setLoupeZoom1to1,
    toggleLoupeZoom,
    peaking,
    setPeaking,
    togglePeaking,
    leftRailOpen,
    setLeftRailOpen,
    toggleLeftRail,
    rightRailOpen,
    setRightRailOpen,
    toggleRightRail,
    zenMode,
    toggleZenMode,
    hdrStudioOpen,
    setHdrStudioOpen,
    toggleHdrStudio,
    hdrSplitCompare,
    setHdrSplitCompare,
    toggleHdrSplitCompare,

    filterPreset,
    setFilterPreset,
    searchQuery,
    searchResults,
    searchLoading,
    searchError,
    runSearch,
    clearSearch,

    visiblePhotos,
    activePhotoId: activePhoto?.id ?? null,
    activePhoto,
    activeIndex,
    setActivePhotoId,
    comparePhotos,
    counts,

    markPhoto,
    acceptSuggestion,
    stepPhoto,
    jumpNextActionable,
    toggleIgnoreEyes,
    setSceneCategory,
    triggerScan,
    cancelJob,
    cancelQueuedJobs,
    moveFilesToTrash,
    trashUndoStack,
    restoreTrashEntry,
    enqueueLrRejects,
    refreshAll,

    jobsDrawerOpen,
    setJobsDrawerOpen,
    cleanupDrawerOpen,
    setCleanupDrawerOpen,
    shortcutsModalOpen,
    setShortcutsModalOpen,

    toasts,
    pushToast,
    dismissToast,
  };
}

// ---------------------------------------------------------------------------
// context
// ---------------------------------------------------------------------------

const DarkroomContext = createContext<DarkroomStore | null>(null);

/** Owns the one store of the app; mount it once around the light table. */
export function DarkroomProvider({ children }: { children?: ReactNode }) {
  const store = useDarkroomStore();
  return createElement(DarkroomContext.Provider, { value: store }, children);
}

/** The store of the nearest DarkroomProvider. */
export function useDarkroom(): DarkroomStore {
  const store = useContext(DarkroomContext);
  if (!store) throw new Error("useDarkroom() must be used inside <DarkroomProvider>");
  return store;
}
