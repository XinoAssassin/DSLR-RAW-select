/**
 * Wire types of rawselect-server (backend/src/rawselect/server/app.py) and the photo / job /
 * queue shapes built by backend/src/rawselect/worker/store.py, plus the UI's domain metadata
 * and pure formatters. Field names and nullability follow the Python views exactly:
 * `_photo_view`, `_cull_view`, `_mark_view`, JOB_COLUMNS, LR_QUEUE_COLUMNS, JobEvent.to_dict.
 */

// ---------------------------------------------------------------------------
// enums (common/types.py and the CHECK constraints in db/schema)
// ---------------------------------------------------------------------------

export type CullTier = "keep" | "review_suspect" | "reject_dup" | "reject_hard";
export type SceneCategory = "portrait" | "documentary" | "landscape";
export type RawHealth = "ok" | "corrupt_raw" | "unsupported_raw";
export type JobMode = "cull" | "ingest_only";
/** jobs.status; SSE events carry it as `job_status` (the broker's 'succeeded' is 'done'). */
export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled";
/** The broker's own status in an SSE event's `status` field. */
export type BrokerJobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
/** photo_files.file_kind: the backend calls a DNG 'dng_lr_or_native'. */
export type FileKind = "raw_native" | "dng_lr_or_native" | "companion_non_raw";
export type PreviewColorSpace = "adobe_rgb" | "srgb";
export type PreviewSourceKind = "raw_native" | "dng_embedded" | "half_rendered";
export type DiagnosticSourceKind =
  | "libraw_half"
  | "linear_dng_scaled_half"
  | "skipped_unsupported"
  | "corrupt_raw";
export type ToneFamily = "camera_arw" | "lr_dng" | "camera_other";
/** 1 keep, -1 reject, 0 undecided. */
export type UserPick = -1 | 0 | 1;

// ---------------------------------------------------------------------------
// photos
// ---------------------------------------------------------------------------

export interface PhotoFile {
  /** Forward-slash path relative to the media root; under `_trash/` once trashed. */
  rel_path: string;
  ext: string;
  file_kind: FileKind;
  size_bytes: number;
  mtime_epoch: number;
  is_present: boolean;
  /** The original library path while the file sits in the trash, else null. */
  trash_orig_rel_path: string | null;
}

/** exif_meta's typed columns (EXIF_COLUMNS). */
export interface ExifMeta {
  camera_make: string | null;
  camera_model: string | null;
  lens_model: string | null;
  focal_length_mm: number | null;
  focal_35mm: number | null;
  shutter_s: number | null;
  f_number: number | null;
  iso: number | null;
  exposure_bias: number | null;
  gps_lat: number | null;
  gps_lon: number | null;
  gps_alt: number | null;
  raw_width: number | null;
  raw_height: number | null;
}

/** EXIF_SUMMARY_COLUMNS: what the review UI shows next to a verdict. */
export type ExifSummary = Pick<
  ExifMeta,
  "shutter_s" | "f_number" | "iso" | "focal_35mm" | "camera_model"
>;

/** Face 0 (the largest) of the photo, for the review UI. */
export interface MainFace {
  /** [x, y, w, h], normalised to the upright preview. */
  bbox_norm: [number, number, number, number];
  det_score: number;
  width_ratio: number;
  blink_score: number | null;
  ear_min: number | null;
  eye_sharpness_min: number | null;
  eye_sharpness_max: number | null;
  face_count: number;
}

/** The 1:1 focus crop's box in half-decode pixels; (cx, cy) is its centre. */
export interface FocusCropBox {
  cx: number;
  cy: number;
  w: number;
  h: number;
  src_w: number;
  src_h: number;
  /** What centred the crop. */
  source?:
    | "face_af"
    | "face"
    | "af_point"
    | "saliency_focus"
    | "saliency"
    | "sharpest_tile"
    | (string & {});
}

/** `cull` of a photo view (`_cull_view`); null before the first cull. */
export interface CullVerdict {
  scene_id: string | null;
  scene_category: SceneCategory | null;
  category_manual: boolean;
  group_id: string | null;
  tier: CullTier | null;
  deletable: boolean;
  stars: number | null;
  /** 0..1 percentile of quality within the shoot. */
  quality_pct: number | null;
  reasons: string[];
}

/** The one photo shape both stores return (`_photo_view`). */
export interface PhotoView {
  id: number;
  shoot: string;
  rel_dir: string;
  stem: string;
  /** ISO 8601; camera-local wall time, so format it without a timezone conversion. */
  capture_time: string | null;
  capture_epoch: number | null;
  orient: number;
  preview_cs: PreviewColorSpace | null;
  preview_source_kind: PreviewSourceKind | null;
  thumb_key: string | null;
  preview_orig_key: string | null;
  preview_srgb_key: string | null;
  focus_crop_key: string | null;
  focus_crop_box: FocusCropBox | null;
  /** 'discovered' | 'ingested' | 'ingest_failed' | ... */
  status: string;
  in_trash: boolean;
  model_preview_key: string | null;
  display_source_kind: PreviewSourceKind | null;
  model_source_kind: PreviewSourceKind | null;
  diagnostic_source_kind: DiagnosticSourceKind | null;
  tone_family: ToneFamily | null;
  raw_health: RawHealth;
  preview_pipeline_ver: number;

  files: PhotoFile[];
  pixel_rel_path: string | null;
  lr_sync_rel_path: string | null;
  has_redundant_arw_dng_pair: boolean;
  companion_non_raw: string[];
  has_companion_non_raw: boolean;

  user_pick: UserPick;
  user_stars: number | null;
  accepted_suggestion: boolean;

  /** The cull verdict nested; the same values are also flat below. */
  cull: CullVerdict | null;
  scene_category: SceneCategory | null;
  group_id: string | null;
  tier: CullTier | null;
  deletable: boolean;
  model_stars: number | null;
  quality_pct: number | null;
  reasons: string[];
  scene_id: string | null;
  category_manual: boolean;

  exif: ExifMeta | null;
  exif_summary: ExifSummary | null;
  main_face: MainFace | null;
}

export type SearchPhotoItem = PhotoView & { score: number };

export interface PhotoListResponse {
  items: PhotoView[];
  limit: number;
  offset: number;
  /** null when this page was the last one. */
  next_offset: number | null;
}

export interface SearchResponse {
  query: string;
  model: string;
  items: SearchPhotoItem[];
}

// ---------------------------------------------------------------------------
// shoots and cull switches
// ---------------------------------------------------------------------------

export interface ShootSummary {
  shoot: string;
  photo_count: number;
  preview_count: number;
  first_capture_epoch: number | null;
  last_capture_epoch: number | null;
}

export interface ShootOptionsResponse {
  shoot: string;
  ignore_eyes: boolean;
  options: Record<string, string>;
}

/** cull_tier_counts: {photos, deletable, <tier>: n}; tiers with no frames are absent. */
export interface RecullCounts {
  photos: number;
  deletable: number;
  keep?: number;
  review_suspect?: number;
  reject_dup?: number;
  reject_hard?: number;
}

export interface SetShootOptionsResponse extends ShootOptionsResponse {
  counts: RecullCounts;
  recull_ms: number;
}

export interface SetSceneCategoryResponse {
  shoot: string;
  scene_id: string;
  category: SceneCategory;
  /** Photos whose category changed. */
  photos: number;
  counts: RecullCounts;
  recull_ms: number;
}

// ---------------------------------------------------------------------------
// marks
// ---------------------------------------------------------------------------

/** At least one field must be given. */
export interface MarkRequest {
  user_pick?: UserPick | null;
  user_stars?: number | null;
  accepted_suggestion?: boolean | null;
}

export interface MarkResponse {
  photo_id: number;
  user_pick: UserPick;
  user_stars: number | null;
  accepted_suggestion: boolean;
  updated_at: string | null;
}

// ---------------------------------------------------------------------------
// jobs
// ---------------------------------------------------------------------------

export interface JobRecord {
  id: string;
  job_type: string;
  target_dir: string | null;
  mode: JobMode;
  status: JobStatus;
  stage_current: string | null;
  done_count: number;
  total_count: number;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

/** One `event: progress` message of GET /api/v1/jobs/events. */
export interface JobEvent {
  job_id: string;
  status: BrokerJobStatus;
  stage: string | null;
  done: number;
  total: number;
  message: string;
  job_status: JobStatus;
}

export interface ScanRequest {
  /** Dir under the media root; empty / null = the whole library. */
  target_dir?: string | null;
  retry_failed?: boolean;
  mode?: JobMode;
  /** One job per year/date folder under `target_dir` instead of a single job. */
  split_by_shoot?: boolean;
  /** The order the split jobs are queued in. */
  order?: FolderSortOrder;
  /** With `split_by_shoot`: leave out the folders the mode has nothing left to do for. */
  skip_done?: boolean;
}

export interface ScanResponse {
  /** The (first) queued job; null when a split scan found every folder done. */
  job_id: string | null;
  job_ids?: string[];
  /** "queued", or "skipped" when nothing was queued. */
  status: string;
  target_dir: string | null;
  retry_failed: boolean;
  mode: JobMode;
  split_by_shoot?: boolean;
  order?: FolderSortOrder;
  queued_count?: number;
  skipped_count?: number;
  dirs?: string[];
}

export interface CancelQueuedJobsResponse {
  cancelled_count: number;
  job_ids: string[];
}

// ---------------------------------------------------------------------------
// library folders
// ---------------------------------------------------------------------------

export type FolderScanStatus = "new" | "partial" | "indexed" | "culled";
export type FolderSortOrder = "asc" | "desc";

/** One year/date folder of the library, as GET /api/v1/library/folders found it on disk. */
export interface LibraryFolderItem {
  /** Relative to the media root, e.g. "2024/2024-07-11". */
  rel_dir: string;
  year: string;
  shoot: string;
  file_count: number;
  raw_count: number;
  dng_count: number;
  indexed_count: number;
  culled_count: number;
  status: FolderScanStatus;
  active_job_status: "queued" | "running" | null;
}

export interface LibraryYearGroup {
  year: string;
  folder_count: number;
  file_count: number;
  pending_count: number;
  folders: LibraryFolderItem[];
}

export interface LibraryFoldersResponse {
  target_dir: string | null;
  order: FolderSortOrder;
  total_folders: number;
  total_files: number;
  pending_folders: number;
  years: LibraryYearGroup[];
}

// ---------------------------------------------------------------------------
// soft delete
// ---------------------------------------------------------------------------

export interface TrashRequest {
  photo_id?: number | null;
  /** Paths relative to the media root; restore takes the original library paths. */
  rel_paths: string[];
}

export interface TrashMovedPair {
  rel_path: string;
  trash_rel_path: string;
}

export interface TrashMoveResponse {
  moved: TrashMovedPair[];
  /** Present when the request named a photo_id. */
  photo?: PhotoView | null;
}

export interface TrashRestoreResponse {
  restored: string[];
  photo?: PhotoView | null;
}

// ---------------------------------------------------------------------------
// Lightroom reject queue
// ---------------------------------------------------------------------------

export interface LrPendingReject {
  id: number;
  photo_id: number;
  target_rel_path: string;
  action: string;
  queued_at: string;
  synced_at: string | null;
}

export interface LrEnqueueResponse {
  queued: LrPendingReject[];
  /** Photo ids with no library RAW / DNG to flag. */
  skipped: number[];
}

export interface LrAckResponse {
  acked: number;
}

export interface HealthResponse {
  status: "ok";
  service: string;
}

// ---------------------------------------------------------------------------
// HDR Studio (single-RAW Ultra HDR Gain Map recipes)
// ---------------------------------------------------------------------------

/** A non-destructive HDR recipe; the ranges are RECIPE_RANGES in imaging/hdr.py. */
export interface HdrRecipe {
  /** -3.0 .. +3.0 */
  exposure_ev: number;
  /** 0.5 .. 4.0 */
  hdr_headroom_ev: number;
  /** -1.0 .. +1.0 */
  highlights: number;
  /** -1.0 .. +1.0 */
  shadows: number;
  /** -0.5 .. +0.5 */
  contrast: number;
  /** -0.5 .. +0.5 */
  saturation: number;
  /** -1.0 .. +1.0 */
  wb_temp: number;
  /** -1.0 .. +1.0 */
  wb_tint: number;
  preset: string | null;
}

/** The numeric fields of a recipe: one slider each. */
export type HdrRecipeParam = Exclude<keyof HdrRecipe, "preset">;

export interface HdrRecipeResponse {
  photo_id: number;
  /** False while the photo has no recipe of its own: `recipe` is then the default. */
  saved: boolean;
  recipe: HdrRecipe;
  presets: Record<string, HdrRecipe>;
  updated_at: string | null;
  last_exported_at: string | null;
  last_export_relpath: string | null;
  /** True when the server has an export folder for the `hdr-export` job. */
  export_dir_configured: boolean;
}

/** The X-HDR-* headers of a preview render; null for a header that is missing or not a number. */
export interface HdrPreviewMeta {
  /** log2 headroom the gain map really uses, EV. */
  headroomMax: number | null;
  /** The RAW's peak luminance after the auto-exposure gain, ×SDR white. */
  peakLinear: number | null;
  /** The auto-exposure multiplier of the decode. */
  baseGain: number | null;
}

export interface HdrPreviewResult {
  /** An ISO 21496-1 Ultra HDR Gain Map JPEG. */
  blob: Blob;
  meta: HdrPreviewMeta;
}

export interface HdrPreviewRequest extends Partial<HdrRecipe> {
  max_long_side?: number;
  quality?: number;
}

export interface HdrExportRequest {
  photo_ids: number[];
  quality?: number;
}

export interface HdrExportResponse {
  job_id: string;
  status: string;
  photo_count: number;
}

/** HdrRecipe() of imaging/hdr.py. */
export const DEFAULT_HDR_RECIPE: Readonly<HdrRecipe> = {
  exposure_ev: 0,
  hdr_headroom_ev: 2,
  highlights: 0,
  shadows: 0,
  contrast: 0,
  saturation: 0,
  wb_temp: 0,
  wb_tint: 0,
  preset: null,
};

// ---------------------------------------------------------------------------
// UI domain metadata
// ---------------------------------------------------------------------------

export type ReasonTone = "hard" | "dup" | "suspect" | "muted";

export interface ReasonMeta {
  label: string;
  tone: ReasonTone;
  hint: string;
}

export const REASON_META = {
  misfocus_subject: {
    label: "主体失焦",
    tone: "hard",
    hint: "主体（眼部或主体区域）明显比同一机位的其他帧糊，或整体清晰度极低",
  },
  motion_blur: {
    label: "快门手抖糊",
    tone: "hard",
    hint: "模糊带方向性（或快门慢于安全快门），多为手抖或主体运动",
  },
  eyes_closed: {
    label: "闭眼",
    tone: "hard",
    hint: "主脸闭眼，而同一场景里同一人有睁眼的一张",
  },
  eyes_suspect: {
    label: "疑似闭眼",
    tone: "suspect",
    hint: "眼睛开合度偏低，可能是眨眼或眯眼，请复核",
  },
  exposure_off: {
    label: "曝光偏差",
    tone: "hard",
    hint: "整幅与人脸亮度同向明显偏离同一机位的其他帧",
  },
  exposure_suspect: {
    label: "疑似曝光偏差",
    tone: "suspect",
    hint: "整幅或人脸亮度偏离同一机位的其他帧，或脸部高光溢出",
  },
  worse_in_group: {
    label: "同组次优",
    tone: "dup",
    hint: "人像近重复连拍组中有更好的一张",
  },
  corrupt_raw: {
    label: "原片损坏",
    tone: "hard",
    hint: "RAW 文件无法解码，可能在拷贝或存储时损坏",
  },
  diagnostic_skipped_unsupported: {
    label: "不支持该RAW格式",
    tone: "muted",
    hint: "LibRaw 不支持此 RAW，跳过了对焦诊断，仅凭预览判断",
  },
  diagnostic_missing: {
    label: "未执行对焦诊断",
    tone: "muted",
    hint: "尚无半尺寸解码的对焦诊断结果，可重新扫描补齐",
  },
} as const satisfies Record<string, ReasonMeta>;

export type CullReason = keyof typeof REASON_META;

export function getReasonMeta(reason: string): ReasonMeta {
  if (Object.prototype.hasOwnProperty.call(REASON_META, reason)) {
    return REASON_META[reason as CullReason];
  }
  return { label: reason, tone: "muted", hint: "未知原因代码" };
}

export interface TierMeta {
  label: string;
  shortLabel: string;
  tone: "keep" | "suspect" | "dup" | "hard";
}

export const TIER_META: Record<CullTier, TierMeta> = {
  keep: { label: "建议保留", shortLabel: "保留", tone: "keep" },
  review_suspect: { label: "疑似复核", shortLabel: "复核", tone: "suspect" },
  reject_dup: { label: "连拍次优", shortLabel: "次优", tone: "dup" },
  reject_hard: { label: "建议删除", shortLabel: "删废", tone: "hard" },
};

export interface CategoryMeta {
  label: string;
  hint: string;
}

export const CATEGORY_META: Record<SceneCategory, CategoryMeta> = {
  portrait: { label: "人像", hint: "完整初筛：连拍分组、闭眼、对焦与曝光" },
  documentary: { label: "纪实", hint: "仅标记失焦与糊片，不做连拍取舍" },
  landscape: { label: "风光", hint: "仅标记失焦与糊片，不做连拍取舍" },
};

export const CATEGORY_ORDER: readonly SceneCategory[] = ["portrait", "documentary", "landscape"];

// ---------------------------------------------------------------------------
// formatters
// ---------------------------------------------------------------------------

const EMPTY = "—";

function isNum(v: number | null | undefined): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** Up to `digits` decimals, trailing zeros dropped: 2.80 -> "2.8", 8.0 -> "8". */
function trimFixed(v: number, digits: number): string {
  return String(Number(v.toFixed(digits)));
}

/** 0.004 -> "1/250s", 0.5 -> "1/2s", 0.4 -> "0.4s", 2 -> "2s", 1.3 -> "1.3s". */
export function formatShutter(s: number | null | undefined): string {
  if (!isNum(s) || s <= 0) return EMPTY;
  if (s >= 1) return `${trimFixed(s, 1)}s`;
  const denom = 1 / s;
  const rounded = Math.round(denom);
  if (denom >= 3 || Math.abs(denom - rounded) < 0.05) return `1/${rounded}s`;
  return `${trimFixed(s, 1)}s`;
}

/** 2.8 -> "f/2.8", 8 -> "f/8". */
export function formatAperture(f: number | null | undefined): string {
  if (!isNum(f) || f <= 0) return EMPTY;
  return `f/${trimFixed(f, 1)}`;
}

export function formatIso(iso: number | null | undefined): string {
  if (!isNum(iso) || iso <= 0) return EMPTY;
  return `ISO ${Math.round(iso)}`;
}

/** The 35 mm equivalent first; the real focal length is added when they differ (crop modes). */
export function formatFocal(focal35: number | null | undefined, focal?: number | null): string {
  const has35 = isNum(focal35) && focal35 > 0;
  const hasReal = isNum(focal) && focal > 0;
  if (has35 && hasReal && Math.abs(focal35 - focal) >= 1) {
    return `${trimFixed(focal, 1)}mm (≈${Math.round(focal35)}mm)`;
  }
  if (has35) return `${Math.round(focal35)}mm`;
  if (hasReal) return `${trimFixed(focal, 1)}mm`;
  return EMPTY;
}

const BYTE_UNITS = ["B", "KB", "MB", "GB", "TB"] as const;

/** Binary units: 1536 -> "1.5 KB", 42_300_000 -> "40.3 MB". */
export function formatBytes(bytes: number | null | undefined): string {
  if (!isNum(bytes) || bytes < 0) return EMPTY;
  let v = bytes;
  let unit = 0;
  while (v >= 1024 && unit < BYTE_UNITS.length - 1) {
    v /= 1024;
    unit += 1;
  }
  if (unit === 0) return `${Math.round(v)} B`;
  return `${v >= 100 ? v.toFixed(0) : v.toFixed(1)} ${BYTE_UNITS[unit]}`;
}

const ISO_WALL_TIME = /^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2})?)/;

/** "2025-05-17T14:03:22+08:00" -> "2025-05-17 14:03:22". The camera's wall-clock time is
 *  kept as written: converting to the browser's timezone would move a trip's photos. */
export function formatCaptureTime(iso: string | null | undefined): string {
  if (!iso) return EMPTY;
  const m = ISO_WALL_TIME.exec(iso.trim());
  if (m) return `${m[1]} ${m[2]}`;
  return iso;
}

/** quality_pct is a 0..1 percentile within the shoot: 0.734 -> "73%". */
export function formatQualityPct(pct: number | null | undefined): string {
  if (!isNum(pct)) return EMPTY;
  const percent = pct <= 1 ? pct * 100 : pct;
  return `${Math.round(Math.min(100, Math.max(0, percent)))}%`;
}
