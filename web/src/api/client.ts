/**
 * Typed fetch helpers for every rawselect-server endpoint (backend/src/rawselect/server/app.py),
 * the SSE job-progress subscription, cache-keyed image URL builders and neighbour prefetch.
 */
import type {
  CancelQueuedJobsResponse,
  CullTier,
  FolderSortOrder,
  HdrExportRequest,
  HdrExportResponse,
  HdrPreviewMeta,
  HdrPreviewRequest,
  HdrPreviewResult,
  HdrRecipe,
  HdrRecipeResponse,
  HealthResponse,
  JobEvent,
  JobRecord,
  LibraryFoldersResponse,
  LrAckResponse,
  LrEnqueueResponse,
  LrPendingReject,
  MarkRequest,
  MarkResponse,
  PhotoListResponse,
  PhotoView,
  ScanRequest,
  ScanResponse,
  SceneCategory,
  SearchResponse,
  SetSceneCategoryResponse,
  SetShootOptionsResponse,
  ShootOptionsResponse,
  ShootSummary,
  TrashMoveResponse,
  TrashRequest,
  TrashRestoreResponse,
} from "./types";

export const API_BASE = "/api/v1";

// ---------------------------------------------------------------------------
// errors and the request core
// ---------------------------------------------------------------------------

/** A non-2xx answer (or, with status 0, a network failure). `detail` is FastAPI's message. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(status > 0 ? `HTTP ${status}: ${detail}` : detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

/** FastAPI sends {"detail": "..."} for HTTPException and {"detail": [{loc, msg}, ...]} for
 *  request validation errors (422). */
function extractDetail(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      const msgs = detail.map((d) => {
        if (d && typeof d === "object" && "msg" in d) {
          const loc = Array.isArray((d as { loc?: unknown }).loc)
            ? (d as { loc: unknown[] }).loc.filter((p) => p !== "body" && p !== "query").join(".")
            : "";
          const msg = String((d as { msg: unknown }).msg);
          return loc ? `${loc}: ${msg}` : msg;
        }
        return JSON.stringify(d);
      });
      if (msgs.length) return msgs.join("; ");
    }
    if (detail != null) return JSON.stringify(detail);
  }
  return fallback;
}

export interface RequestOptions {
  signal?: AbortSignal;
}

type QueryValue = string | number | boolean | null | undefined;

/** "?a=1&b=true" from the defined values; "" when none are. */
export function buildQuery(params: Record<string, QueryValue>): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "") continue;
    qs.set(k, String(v));
  }
  const s = qs.toString();
  return s ? `?${s}` : "";
}

type RequestInitJson = RequestInit & { json?: unknown };

/** The fetch itself: JSON request headers and body, a network failure as ApiError(0). */
async function send(path: string, init: RequestInitJson, accept: string): Promise<Response> {
  const { json, headers, ...rest } = init;
  const reqInit: RequestInit = {
    ...rest,
    headers: {
      Accept: accept,
      ...(json !== undefined ? { "Content-Type": "application/json" } : {}),
      ...(headers as Record<string, string> | undefined),
    },
  };
  if (json !== undefined) reqInit.body = JSON.stringify(json);

  try {
    return await fetch(`${API_BASE}${path}`, reqInit);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, `网络错误：${e instanceof Error ? e.message : String(e)}`);
  }
}

/** The answer's text and, when it is JSON, the parsed body. */
async function readBody(res: Response): Promise<{ text: string; body: unknown }> {
  const text = await res.text();
  let body: unknown = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = null;
    }
  }
  return { text, body };
}

function errorFrom(res: Response, text: string, body: unknown): ApiError {
  const fallback = text && body === null ? text.slice(0, 300) : res.statusText || `HTTP ${res.status}`;
  return new ApiError(res.status, extractDetail(body, fallback));
}

async function request<T>(path: string, init: RequestInitJson = {}): Promise<T> {
  const res = await send(path, init, "application/json");
  const { text, body } = await readBody(res);
  if (!res.ok) throw errorFrom(res, text, body);
  return body as T;
}

const enc = encodeURIComponent;

// ---------------------------------------------------------------------------
// service and jobs
// ---------------------------------------------------------------------------

export function getHealth(opts?: RequestOptions): Promise<HealthResponse> {
  return request("/health", { signal: opts?.signal });
}

export function startScan(body: ScanRequest): Promise<ScanResponse> {
  return request("/jobs/scan", { method: "POST", json: body });
}

export function listJobs(limit?: number, opts?: RequestOptions): Promise<JobRecord[]> {
  return request(`/jobs${buildQuery({ limit })}`, { signal: opts?.signal });
}

export function getJob(jobId: string, opts?: RequestOptions): Promise<JobRecord> {
  return request(`/jobs/${enc(jobId)}`, { signal: opts?.signal });
}

/** Cancels one queued job; the answer is the job as it is afterwards. */
export function cancelJob(jobId: string, opts?: RequestOptions): Promise<JobRecord> {
  return request(`/jobs/${enc(jobId)}/cancel`, { method: "POST", signal: opts?.signal });
}

/** Cancels every job still waiting in the queue; running jobs are left alone. */
export function cancelQueuedJobs(opts?: RequestOptions): Promise<CancelQueuedJobsResponse> {
  return request("/jobs/cancel-queued", { method: "POST", signal: opts?.signal });
}

/** The year/date folders found on disk under the media root (or `target_dir`), by year. */
export function listLibraryFolders(
  params: { target_dir?: string | null; order?: FolderSortOrder } = {},
  opts?: RequestOptions,
): Promise<LibraryFoldersResponse> {
  return request(`/library/folders${buildQuery({ target_dir: params.target_dir, order: params.order })}`, {
    signal: opts?.signal,
  });
}

/**
 * Listen to every job's progress over SSE. EventSource reconnects by itself after a drop;
 * `onConnectionChange` reports each open / error so the UI can show a live indicator.
 * Returns the unsubscribe function.
 */
export function subscribeJobEvents(
  onEvent: (ev: JobEvent) => void,
  onConnectionChange?: (connected: boolean) => void,
): () => void {
  if (typeof EventSource === "undefined") {
    onConnectionChange?.(false);
    return () => {};
  }
  const es = new EventSource(`${API_BASE}/jobs/events`);
  let closed = false;
  const onProgress = (e: MessageEvent<string>) => {
    let ev: JobEvent;
    try {
      ev = JSON.parse(e.data) as JobEvent;
    } catch {
      return;
    }
    if (ev && typeof ev.job_id === "string") onEvent(ev);
  };
  es.addEventListener("progress", onProgress as EventListener);
  es.onopen = () => {
    if (!closed) onConnectionChange?.(true);
  };
  es.onerror = () => {
    if (!closed) onConnectionChange?.(false);
  };
  return () => {
    closed = true;
    es.removeEventListener("progress", onProgress as EventListener);
    es.close();
    onConnectionChange?.(false);
  };
}

// ---------------------------------------------------------------------------
// shoots and photos
// ---------------------------------------------------------------------------

export function listShoots(opts?: RequestOptions): Promise<ShootSummary[]> {
  return request("/shoots", { signal: opts?.signal });
}

export function getShootOptions(shoot: string, opts?: RequestOptions): Promise<ShootOptionsResponse> {
  return request(`/shoots/${enc(shoot)}/options`, { signal: opts?.signal });
}

/** Switches the closed-eye rules for the shoot; the server re-culls it at once. */
export function setShootOptions(shoot: string, ignoreEyes: boolean): Promise<SetShootOptionsResponse> {
  return request(`/shoots/${enc(shoot)}/options`, {
    method: "POST",
    json: { ignore_eyes: ignoreEyes },
  });
}

/** The user's category for one scene; the server re-culls the shoot at once. */
export function setSceneCategory(
  shoot: string,
  sceneId: string,
  category: SceneCategory,
): Promise<SetSceneCategoryResponse> {
  return request(`/shoots/${enc(shoot)}/scenes/${enc(sceneId)}/category`, {
    method: "POST",
    json: { category },
  });
}

export interface ListPhotosParams {
  shoot?: string | null;
  tier?: CullTier | null;
  deletable?: boolean | null;
  has_companion_non_raw?: boolean | null;
  has_redundant_arw_dng?: boolean | null;
  include_trashed?: boolean;
  /** 1..1000, server default 200. */
  limit?: number;
  offset?: number;
}

export function listPhotos(params: ListPhotosParams = {}, opts?: RequestOptions): Promise<PhotoListResponse> {
  return request(
    `/photos${buildQuery({
      shoot: params.shoot,
      tier: params.tier,
      deletable: params.deletable,
      has_companion_non_raw: params.has_companion_non_raw,
      has_redundant_arw_dng: params.has_redundant_arw_dng,
      include_trashed: params.include_trashed,
      limit: params.limit,
      offset: params.offset,
    })}`,
    { signal: opts?.signal },
  );
}

export function getPhoto(photoId: number, opts?: RequestOptions): Promise<PhotoView> {
  return request(`/photos/${photoId}`, { signal: opts?.signal });
}

export interface SearchPhotosParams {
  /** Natural language, Chinese or English. */
  q: string;
  shoot?: string | null;
  category?: SceneCategory | null;
  tier?: CullTier | null;
  /** 1..500, server default 50. */
  limit?: number;
}

export function searchPhotos(params: SearchPhotosParams, opts?: RequestOptions): Promise<SearchResponse> {
  return request(
    `/search${buildQuery({
      q: params.q,
      shoot: params.shoot,
      category: params.category,
      tier: params.tier,
      limit: params.limit,
    })}`,
    { signal: opts?.signal },
  );
}

export function markPhoto(photoId: number, body: MarkRequest): Promise<MarkResponse> {
  return request(`/photos/${photoId}/mark`, { method: "POST", json: body });
}

// ---------------------------------------------------------------------------
// soft delete
// ---------------------------------------------------------------------------

export function moveToTrash(body: TrashRequest): Promise<TrashMoveResponse> {
  return request("/trash/move", { method: "POST", json: body });
}

/** `rel_paths` are the original library paths of the trashed files. */
export function restoreFromTrash(body: TrashRequest): Promise<TrashRestoreResponse> {
  return request("/trash/restore", { method: "POST", json: body });
}

// ---------------------------------------------------------------------------
// Lightroom reject queue
// ---------------------------------------------------------------------------

export function enqueueLrRejects(photoIds: number[]): Promise<LrEnqueueResponse> {
  return request("/lightroom/enqueue-rejects", { method: "POST", json: { photo_ids: photoIds } });
}

export function listPendingLrRejects(opts?: RequestOptions): Promise<LrPendingReject[]> {
  return request("/lightroom/pending-rejects", { signal: opts?.signal });
}

export function ackLrRejects(ids: number[]): Promise<LrAckResponse> {
  return request("/lightroom/ack-rejects", { method: "POST", json: { ids } });
}

// ---------------------------------------------------------------------------
// HDR Studio
// ---------------------------------------------------------------------------

export function getHdrRecipe(photoId: number, opts?: RequestOptions): Promise<HdrRecipeResponse> {
  return request(`/photos/${photoId}/hdr/recipe`, { signal: opts?.signal });
}

export function saveHdrRecipe(
  photoId: number,
  recipe: Partial<HdrRecipe>,
  opts?: RequestOptions,
): Promise<HdrRecipeResponse> {
  return request(`/photos/${photoId}/hdr/recipe`, { method: "PUT", json: recipe, signal: opts?.signal });
}

/** Drops the photo's recipe; the answer carries the default one. */
export function deleteHdrRecipe(photoId: number, opts?: RequestOptions): Promise<HdrRecipeResponse> {
  return request(`/photos/${photoId}/hdr/recipe`, { method: "DELETE", signal: opts?.signal });
}

function headerNumber(headers: Headers, name: string): number | null {
  const raw = headers.get(name);
  if (raw === null || raw.trim() === "") return null;
  const v = Number(raw);
  return Number.isFinite(v) ? v : null;
}

/**
 * Renders the recipe to an Ultra HDR Gain Map JPEG. The bytes come back as a Blob for an
 * object URL on an <img>: the browser must decode the gain map itself, so they never pass
 * through a canvas.
 */
export async function renderHdrPreview(
  photoId: number,
  body: HdrPreviewRequest,
  opts?: RequestOptions,
): Promise<HdrPreviewResult> {
  const res = await send(
    `/photos/${photoId}/hdr/preview`,
    { method: "POST", json: body, signal: opts?.signal },
    "image/jpeg, application/json",
  );
  if (!res.ok) {
    const { text, body: errBody } = await readBody(res);
    throw errorFrom(res, text, errBody);
  }
  const meta: HdrPreviewMeta = {
    headroomMax: headerNumber(res.headers, "X-HDR-Headroom-Max"),
    peakLinear: headerNumber(res.headers, "X-HDR-Peak-Linear"),
    baseGain: headerNumber(res.headers, "X-HDR-Base-Gain"),
  };
  return { blob: await res.blob(), meta };
}

/** The full-size Ultra HDR JPEG of the photo's saved recipe, served as an attachment. */
export function photoHdrDownloadUrl(photoId: number, quality = 92): string {
  return `${API_BASE}/photos/${photoId}/hdr/download${buildQuery({ quality })}`;
}

export function startHdrExportJob(body: HdrExportRequest, opts?: RequestOptions): Promise<HdrExportResponse> {
  return request("/jobs/hdr-export", { method: "POST", json: body, signal: opts?.signal });
}

// ---------------------------------------------------------------------------
// cache-keyed image URLs
// ---------------------------------------------------------------------------

/** "previews/ab/cd/<sha256>_orig.jpg" -> the first 16 hex of the sha. Keys are content-addressed
 *  (sha of the file's own bytes), so a rebuilt image gets a new URL and the old one stays
 *  immutable in the browser cache. */
export function shortCacheKey(key: string | null | undefined): string {
  if (!key) return "";
  const base = key.slice(key.lastIndexOf("/") + 1);
  const stem = base.split(/[_.]/, 1)[0] ?? "";
  return stem.slice(0, 16);
}

function imageUrl(photoId: number, kind: string, key: string | null | undefined): string {
  const k = shortCacheKey(key);
  return `${API_BASE}/photos/${photoId}/${kind}${k ? `?k=${enc(k)}` : ""}`;
}

export function photoThumbUrl(photoId: number, thumbKey?: string | null): string {
  return imageUrl(photoId, "thumb", thumbKey);
}

export function photoPreviewUrl(photoId: number, previewKey?: string | null): string {
  return imageUrl(photoId, "preview", previewKey);
}

export function photoFocusCropUrl(photoId: number, cropKey?: string | null): string {
  return imageUrl(photoId, "focus-crop", cropKey);
}

// ---------------------------------------------------------------------------
// neighbour prefetch
// ---------------------------------------------------------------------------

const PREFETCH_LIMIT = 120;
const prefetched = new Set<string>();

function prefetchUrl(url: string): void {
  if (prefetched.has(url)) return;
  if (prefetched.size >= PREFETCH_LIMIT) {
    // a Set iterates in insertion order: drop the oldest
    const oldest = prefetched.values().next().value;
    if (oldest !== undefined) prefetched.delete(oldest);
  }
  prefetched.add(url);
  const img = new Image();
  img.decoding = "async";
  img.src = url;
}

/** Warm the browser cache with the previews and focus crops the user is about to step to:
 *  the next three photos and the previous one. Photos without a cached image are skipped. */
export function prefetchPhotoNeighbors(photos: readonly PhotoView[], centerIndex: number): void {
  if (typeof Image === "undefined" || centerIndex < 0 || centerIndex >= photos.length) return;
  for (const offset of [1, 2, 3, -1]) {
    const p = photos[centerIndex + offset];
    if (!p) continue;
    if (p.preview_orig_key) prefetchUrl(photoPreviewUrl(p.id, p.preview_orig_key));
    if (p.focus_crop_key) prefetchUrl(photoFocusCropUrl(p.id, p.focus_crop_key));
  }
}

/** For tests: forget which URLs were prefetched. */
export function resetPrefetchCache(): void {
  prefetched.clear();
}
