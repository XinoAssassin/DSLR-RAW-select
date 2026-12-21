/**
 * The jobs drawer: the year/date folder tree found on disk with its one-click batch scans, the
 * manual "scan and process" form (cull or ingest_only) and the live job queue, the polled job
 * list overlaid with the latest SSE progress of each job.
 */
import { ChevronDown, ChevronRight, LoaderCircle, RefreshCw, ScanSearch, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";

import * as api from "../api/client";
import type {
  FolderSortOrder,
  JobMode,
  JobStatus,
  LibraryFolderItem,
  LibraryFoldersResponse,
  LibraryYearGroup,
  ScanRequest,
} from "../api/types";
import { errorText, useDarkroom } from "../state/useDarkroomStore";

const FOCUS_RING = "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";
const SMALL_BUTTON = `shrink-0 rounded-[3px] border border-hairline px-2 text-[11px] text-ink-secondary hover:bg-control-hover hover:text-ink-primary disabled:pointer-events-none disabled:opacity-40 ${FOCUS_RING}`;

const MODES: readonly { mode: JobMode; title: string; detail: string }[] = [
  {
    mode: "cull",
    title: "完整废片初筛",
    detail: "新拍场次使用，执行半分辨率解码、眼部/主体失焦与手抖检测及连拍分组。",
  },
  {
    mode: "ingest_only",
    title: "仅归档索引",
    detail: "历史已精修老图使用，只建预览缓存与 SigLIP 2 语义搜索索引，跳过重解码。",
  },
];

const MODE_LABEL: Record<JobMode, string> = { cull: "初筛", ingest_only: "仅归档" };

const ORDERS: readonly { order: FolderSortOrder; label: string }[] = [
  { order: "asc", label: "按年份-日期正序" },
  { order: "desc", label: "最新优先" },
];

const TONE_IDLE = "border-hairline-strong text-ink-secondary";
const TONE_ACTIVE = "border-pick/40 text-pick";
const TONE_DONE = "border-hairline text-ink-muted";

const STATUS_META: Record<JobStatus, { label: string; tone: string }> = {
  queued: { label: "排队中", tone: TONE_IDLE },
  running: { label: "运行中", tone: TONE_ACTIVE },
  done: { label: "已完成", tone: TONE_DONE },
  failed: { label: "失败", tone: "border-reject-hard/40 text-reject-hard" },
  cancelled: { label: "已取消", tone: TONE_DONE },
};

/** A folder's pill: its job when one is queued or running, else how far it has been processed. */
function folderPill(f: LibraryFolderItem): { label: string; tone: string } {
  if (f.active_job_status === "running") return STATUS_META.running;
  if (f.active_job_status === "queued") return STATUS_META.queued;
  switch (f.status) {
    case "culled":
      return { label: "已初筛", tone: TONE_DONE };
    case "indexed":
      return { label: "已索引", tone: TONE_DONE };
    case "partial":
      return { label: "部分", tone: TONE_IDLE };
    default:
      return { label: "未扫描", tone: TONE_IDLE };
  }
}

/** The virtual group of folders outside a year directory has no directory of its own to scan. */
function yearIsDirectory(y: LibraryYearGroup): boolean {
  return y.folders.length > 0 && y.folders.every((f) => f.rel_dir.startsWith(`${y.year}/`));
}

/** Whether a folder still has work left under `m` when skipping completed folders. */
function isFolderPendingForMode(f: LibraryFolderItem, m: JobMode): boolean {
  if (m === "ingest_only") return f.status !== "indexed" && f.status !== "culled";
  return f.status !== "culled";
}

interface QueueRow {
  id: string;
  jobType: string | null;
  status: JobStatus;
  mode: JobMode | null;
  targetDir: string | null;
  stage: string | null;
  done: number;
  total: number;
  message: string | null;
  error: string | null;
  createdAt: string | null;
  known: boolean;
}

function pad(n: number): string {
  return String(n).padStart(2, "0");
}

function formatCount(n: number): string {
  return n.toLocaleString("en-US");
}

/** Server timestamps are absolute: shown in the browser's local time. */
function formatJobTime(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

/** The selected shoot's directory relative to the media root, as the loaded photos know it. */
function shootDir(shoot: string, relDirs: readonly string[]): string {
  for (const dir of relDirs) {
    const parts = dir.split("/");
    const i = parts.indexOf(shoot);
    if (i >= 0) return parts.slice(0, i + 1).join("/");
  }
  return shoot;
}

export function JobsDrawer() {
  const {
    jobsDrawerOpen,
    setJobsDrawerOpen,
    selectedShoot,
    photos,
    jobs,
    liveJobEvents,
    triggerScan,
    cancelJob,
    cancelQueuedJobs,
  } = useDarkroom();
  const [targetDir, setTargetDir] = useState("");
  const [mode, setMode] = useState<JobMode>("cull");
  const [retryFailed, setRetryFailed] = useState(false);
  const [order, setOrder] = useState<FolderSortOrder>("desc");
  const [skipDone, setSkipDone] = useState(true);
  const [splitByShoot, setSplitByShoot] = useState(true);
  /** The action in flight ("manual", "all", "year:2024", "dir:…", "cancel:…"); null when idle. */
  const [busy, setBusy] = useState<string | null>(null);

  const [tree, setTree] = useState<LibraryFoldersResponse | null>(null);
  const [treeLoading, setTreeLoading] = useState(false);
  const [treeError, setTreeError] = useState<string | null>(null);
  const [expandedYears, setExpandedYears] = useState<ReadonlySet<string>>(new Set());
  /** Bumped by every load; an answer of an older one is dropped. */
  const treeGen = useRef(0);

  useEffect(() => {
    if (!jobsDrawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        setJobsDrawerOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [jobsDrawerOpen, setJobsDrawerOpen]);

  const loadTree = useCallback(async () => {
    const gen = ++treeGen.current;
    setTreeLoading(true);
    try {
      const res = await api.listLibraryFolders({ order });
      if (gen !== treeGen.current) return;
      // an older server answers something else: the manual form below still works
      if (!res || !Array.isArray(res.years)) throw new Error("服务端未提供目录列表");
      setTree(res);
      setTreeError(null);
    } catch (e) {
      if (gen !== treeGen.current) return;
      setTree(null);
      setTreeError(errorText(e));
    } finally {
      if (gen === treeGen.current) setTreeLoading(false);
    }
  }, [order]);

  const rows = useMemo<QueueRow[]>(() => {
    const known = new Set(jobs.map((j) => j.id));
    const out: QueueRow[] = jobs.map((j) => {
      const ev = liveJobEvents[j.id];
      return {
        id: j.id,
        jobType: j.job_type,
        status: ev?.job_status ?? j.status,
        mode: j.mode,
        targetDir: j.target_dir,
        stage: ev?.stage ?? j.stage_current,
        done: ev?.done ?? j.done_count,
        total: ev?.total ?? j.total_count,
        message: ev?.message || null,
        error: j.error,
        createdAt: j.created_at,
        known: true,
      };
    });
    // events of jobs the list has not caught up with yet go on top
    const fresh = Object.values(liveJobEvents)
      .filter((ev) => !known.has(ev.job_id))
      .map<QueueRow>((ev) => ({
        id: ev.job_id,
        jobType: null,
        status: ev.job_status,
        mode: null,
        targetDir: null,
        stage: ev.stage,
        done: ev.done,
        total: ev.total,
        message: ev.message || null,
        error: null,
        createdAt: null,
        known: false,
      }));
    return [...fresh, ...out];
  }, [jobs, liveJobEvents]);

  const queuedCount = rows.reduce((n, r) => n + (r.status === "queued" ? 1 : 0), 0);
  /** A job that ends changes its folder's status: the tree follows. */
  const finishedCount = rows.reduce((n, r) => n + (r.status === "done" || r.status === "failed" ? 1 : 0), 0);

  // on open, on a new order and whenever a job finishes
  useEffect(() => {
    if (!jobsDrawerOpen) return;
    void loadTree();
    return () => {
      treeGen.current += 1;
    };
  }, [jobsDrawerOpen, loadTree, finishedCount]);

  if (!jobsDrawerOpen) return null;

  /** One action at a time; the tree is reloaded after it so the 排队中 pills stay true. */
  const run = async (key: string, action: () => Promise<unknown>) => {
    if (busy !== null) return;
    setBusy(key);
    try {
      await action();
    } finally {
      setBusy(null);
    }
    void loadTree();
  };

  const scan = (key: string, req: ScanRequest) => run(key, () => triggerScan(req));

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    void scan("manual", {
      target_dir: targetDir.trim() || null,
      mode,
      retry_failed: retryFailed,
      split_by_shoot: splitByShoot,
      ...(splitByShoot ? { order, skip_done: skipDone } : {}),
    });
  };

  const scanAll = () =>
    scan("all", {
      target_dir: null,
      mode,
      split_by_shoot: true,
      order,
      skip_done: skipDone,
      retry_failed: retryFailed,
    });

  const scanYear = (y: LibraryYearGroup) =>
    scan(`year:${y.year}`, {
      target_dir: y.year,
      mode,
      split_by_shoot: true,
      order,
      skip_done: skipDone,
      retry_failed: retryFailed,
    });

  const scanFolder = (f: LibraryFolderItem) =>
    scan(`dir:${f.rel_dir}`, { target_dir: f.rel_dir, mode, split_by_shoot: false, retry_failed: retryFailed });

  const toggleYear = (year: string) =>
    setExpandedYears((cur) => {
      const next = new Set(cur);
      if (!next.delete(year)) next.add(year);
      return next;
    });

  const yearPendingCount = (y: LibraryYearGroup) =>
    mode === "cull" ? y.pending_count : y.folders.filter((f) => isFolderPendingForMode(f, mode)).length;
  const totalPendingFolders = tree
    ? mode === "cull"
      ? tree.pending_folders
      : tree.years.reduce((sum, y) => sum + y.folders.filter((f) => isFolderPendingForMode(f, mode)).length, 0)
    : 0;

  /** With "skip done" a scan has nothing to queue once no folder is pending for the chosen mode. */
  const nothingPending = (pending: number) => skipDone && pending === 0;
  const allCount = tree ? (skipDone ? totalPendingFolders : tree.total_folders) : 0;
  const allDisabled = busy !== null || !tree || tree.total_folders === 0 || nothingPending(totalPendingFolders);

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <div data-testid="jobs-backdrop" aria-hidden="true" className="absolute inset-0 bg-black/50" onClick={() => setJobsDrawerOpen(false)} />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="扫描与任务"
        className="relative flex h-full w-[460px] max-w-[94vw] flex-col border-l border-hairline bg-panel"
      >
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-hairline px-4">
          <h2 className="text-[13px] font-medium text-ink-primary">扫描与任务</h2>
          <button
            type="button"
            aria-label="关闭"
            onClick={() => setJobsDrawerOpen(false)}
            className={`rounded-[3px] p-1 text-ink-muted hover:bg-control-hover hover:text-ink-primary ${FOCUS_RING}`}
          >
            <X size={15} />
          </button>
        </div>

        <div className="darkroom-scroll min-h-0 flex-1 overflow-y-auto">
          <section aria-label="按年份-日期扫描" className="space-y-3 border-b border-hairline p-4">
            <div className="flex items-center justify-between">
              <h3 className="text-[12px] font-medium text-ink-secondary">自动发现目录（按年份-日期）</h3>
              <button
                type="button"
                aria-label="刷新目录"
                title="刷新目录"
                disabled={treeLoading}
                onClick={() => void loadTree()}
                className={`rounded-[3px] p-1 text-ink-muted hover:bg-control-hover hover:text-ink-primary disabled:opacity-50 ${FOCUS_RING}`}
              >
                <RefreshCw size={13} className={treeLoading ? "animate-spin" : undefined} />
              </button>
            </div>

            <div role="radiogroup" aria-label="处理模式" className="space-y-1.5">
              {MODES.map((m) => {
                const on = mode === m.mode;
                return (
                  <label
                    key={m.mode}
                    className={`flex cursor-pointer gap-2.5 rounded-[3px] border p-2.5 ${
                      on ? "border-hairline-strong bg-surface" : "border-hairline hover:bg-surface/60"
                    }`}
                  >
                    <input
                      type="radio"
                      name="scan-mode"
                      value={m.mode}
                      checked={on}
                      onChange={() => setMode(m.mode)}
                      className="mt-0.5 accent-[#ededee]"
                    />
                    <span className="space-y-0.5">
                      <span className="flex items-baseline gap-2">
                        <span className="text-[12px] text-ink-primary">{m.title}</span>
                        <span className="exif-mono text-[10px] text-ink-muted">{m.mode}</span>
                      </span>
                      <span className="block text-[11px] leading-snug text-ink-secondary">{m.detail}</span>
                    </span>
                  </label>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div role="group" aria-label="入队顺序" className="flex overflow-hidden rounded-[3px] border border-hairline">
                {ORDERS.map((o) => {
                  const on = order === o.order;
                  return (
                    <button
                      key={o.order}
                      type="button"
                      aria-pressed={on}
                      onClick={() => setOrder(o.order)}
                      className={`h-7 px-2.5 text-[11px] ${
                        on ? "bg-control text-ink-primary" : "text-ink-secondary hover:bg-control-hover hover:text-ink-primary"
                      } ${FOCUS_RING}`}
                    >
                      {o.label}
                    </button>
                  );
                })}
              </div>
              <label className="flex items-center gap-2 text-[12px] text-ink-secondary">
                <input
                  type="checkbox"
                  checked={skipDone}
                  onChange={(e) => setSkipDone(e.target.checked)}
                  className="accent-[#ededee]"
                />
                跳过已完成目录
              </label>
            </div>

            <button
              type="button"
              disabled={allDisabled}
              onClick={() => void scanAll()}
              className={`inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-[3px] border border-hairline-strong bg-control text-[12px] text-ink-primary hover:bg-control-hover disabled:pointer-events-none disabled:opacity-50 ${FOCUS_RING}`}
            >
              {busy === "all" ? <LoaderCircle size={13} className="animate-spin" /> : <ScanSearch size={13} />}
              {skipDone ? "一键入队全部未处理" : "一键按日期入队全部目录"}
              {tree && <span className="exif-mono text-[11px] text-ink-secondary">（{formatCount(allCount)} 个目录）</span>}
            </button>

            {tree === null ? (
              <p role={treeError ? "status" : undefined} className="py-3 text-center text-[11px] text-ink-muted">
                {treeError
                  ? `目录列表暂不可用（${treeError}），仍可在下方手动指定路径`
                  : treeLoading
                    ? "正在读取目录…"
                    : "尚未读取目录"}
              </p>
            ) : tree.years.length === 0 ? (
              <p className="py-3 text-center text-[11px] text-ink-muted">媒体库下还没有年份-日期目录</p>
            ) : (
              <>
                <p className="exif-mono text-[10px] text-ink-muted">
                  {formatCount(tree.total_folders)} 场 · {formatCount(tree.total_files)} 张 · 未处理 {formatCount(totalPendingFolders)}
                </p>
                <ul className="space-y-1">
                  {tree.years.map((y) => {
                    const open = expandedYears.has(y.year);
                    const isDir = yearIsDirectory(y);
                    const yearPending = yearPendingCount(y);
                    return (
                      <li key={y.year} data-testid={`year-${y.year}`} className="rounded-[2px] border border-hairline bg-surface/60">
                        <div className="flex items-center gap-1.5 py-1 pl-1.5 pr-1">
                          <button
                            type="button"
                            aria-expanded={open}
                            onClick={() => toggleYear(y.year)}
                            className={`flex min-w-0 flex-1 items-center gap-1.5 rounded-[2px] py-0.5 text-left ${FOCUS_RING}`}
                          >
                            {open ? (
                              <ChevronDown size={13} className="shrink-0 text-ink-muted" />
                            ) : (
                              <ChevronRight size={13} className="shrink-0 text-ink-muted" />
                            )}
                            <span className="exif-mono text-[12px] text-ink-primary">{y.year}</span>
                            <span className="exif-mono truncate text-[10px] text-ink-muted">
                              {formatCount(y.folder_count)} 场 · {formatCount(y.file_count)} 张 · 未处理 {formatCount(yearPending)}
                            </span>
                          </button>
                          <button
                            type="button"
                            disabled={busy !== null || !isDir || nothingPending(yearPending)}
                            title={isDir ? `按日期拆分入队 ${y.year} 下的目录` : "这些目录不在同一年份目录下，请逐个扫描"}
                            onClick={() => void scanYear(y)}
                            className={`h-6 ${SMALL_BUTTON}`}
                          >
                            整年入队
                          </button>
                        </div>
                        {open && (
                          <ul className="border-t border-hairline">
                            {y.folders.map((f) => {
                              const pill = folderPill(f);
                              return (
                                <li
                                  key={f.rel_dir}
                                  data-testid={`folder-${f.rel_dir}`}
                                  className="flex items-center gap-1.5 py-1 pl-6 pr-1 hover:bg-surface"
                                >
                                  <span className="exif-mono min-w-0 flex-1 truncate text-[11px] text-ink-primary" title={f.rel_dir}>
                                    {f.shoot || f.rel_dir}
                                  </span>
                                  <span className="exif-mono shrink-0 text-[10px] text-ink-muted">
                                    {formatCount(f.file_count)} 张 · {formatCount(f.indexed_count)}/{formatCount(f.file_count)}
                                  </span>
                                  <span className={`shrink-0 rounded-[2px] border px-1.5 text-[10px] leading-4 ${pill.tone}`}>
                                    {pill.label}
                                  </span>
                                  <button
                                    type="button"
                                    disabled={busy !== null}
                                    aria-label={`扫描 ${f.rel_dir}`}
                                    onClick={() => void scanFolder(f)}
                                    className={`h-6 ${SMALL_BUTTON}`}
                                  >
                                    扫描
                                  </button>
                                </li>
                              );
                            })}
                          </ul>
                        )}
                      </li>
                    );
                  })}
                </ul>
              </>
            )}
          </section>

          <form onSubmit={onSubmit} className="space-y-3 border-b border-hairline p-4">
            <h3 className="text-[12px] font-medium text-ink-secondary">手动指定路径</h3>

            <div className="space-y-1">
              <label htmlFor="scan-target-dir" className="text-[11px] text-ink-muted">
                目标目录 <span className="exif-mono">（相对 /media/dslr）</span>
              </label>
              <div className="flex gap-1.5">
                <input
                  id="scan-target-dir"
                  value={targetDir}
                  onChange={(e) => setTargetDir(e.target.value)}
                  placeholder="留空 = 全库增量扫描，如 2026/2026-12-06"
                  className="exif-mono h-8 min-w-0 flex-1 rounded-[3px] border border-hairline bg-stage px-2 text-[12px] text-ink-primary placeholder:font-sans placeholder:text-ink-muted focus:border-hairline-strong focus:outline-none"
                />
                {selectedShoot !== null && (
                  <button
                    type="button"
                    onClick={() => setTargetDir(shootDir(selectedShoot, photos.filter((p) => p.shoot === selectedShoot).map((p) => p.rel_dir)))}
                    className={`h-8 ${SMALL_BUTTON}`}
                  >
                    填入当前场次
                  </button>
                )}
              </div>
            </div>

            <div className="space-y-1.5">
              <label className="flex items-center gap-2 text-[12px] text-ink-secondary">
                <input
                  type="checkbox"
                  checked={splitByShoot}
                  onChange={(e) => setSplitByShoot(e.target.checked)}
                  className="accent-[#ededee]"
                />
                按日期子目录拆分入队 <span className="exif-mono text-[10px] text-ink-muted">(split_by_shoot)</span>
              </label>
              <label className="flex items-center gap-2 text-[12px] text-ink-secondary">
                <input
                  type="checkbox"
                  checked={retryFailed}
                  onChange={(e) => setRetryFailed(e.target.checked)}
                  className="accent-[#ededee]"
                />
                重跑此前失败的阶段 <span className="exif-mono text-[10px] text-ink-muted">(retry_failed)</span>
              </label>
            </div>

            <button
              type="submit"
              disabled={busy !== null}
              className={`inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-[3px] border border-hairline-strong bg-control text-[12px] text-ink-primary hover:bg-control-hover disabled:opacity-50 ${FOCUS_RING}`}
            >
              {busy === "manual" ? <LoaderCircle size={13} className="animate-spin" /> : <ScanSearch size={13} />}
              开始扫描入队
            </button>
          </form>

          <section aria-label="实时任务队列" className="space-y-2 p-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-[12px] font-medium text-ink-secondary">实时任务队列</h3>
              <div className="flex items-center gap-2">
                {queuedCount > 0 && (
                  <button
                    type="button"
                    disabled={busy !== null}
                    onClick={() => void run("cancel:all", cancelQueuedJobs)}
                    className={`h-6 ${SMALL_BUTTON}`}
                  >
                    取消全部排队 ({queuedCount})
                  </button>
                )}
                <span className="exif-mono text-[11px] text-ink-muted">{rows.length}</span>
              </div>
            </div>
            {rows.length === 0 ? (
              <p className="py-6 text-center text-[11px] text-ink-muted">还没有任务</p>
            ) : (
              <ul className="space-y-1.5">
                {rows.map((r) => {
                  const st = STATUS_META[r.status];
                  const pct = r.total > 0 ? Math.min(100, (100 * r.done) / r.total) : r.status === "done" ? 100 : 0;
                  const isHdrExport = r.jobType === "hdr_export" || (!r.known && r.stage === "hdr_export");
                  const modeBadge = isHdrExport ? "HDR 导出" : r.mode ? MODE_LABEL[r.mode] : null;
                  const targetLabel = r.targetDir ?? (isHdrExport ? "批量 Ultra HDR" : r.known ? "全库" : `任务 ${r.id.slice(0, 8)}`);
                  return (
                    <li key={r.id} data-testid={`job-${r.id}`} className="space-y-1.5 rounded-[2px] border border-hairline bg-surface/60 p-2.5">
                      <div className="flex items-center gap-1.5">
                        <span className={`rounded-[2px] border px-1.5 text-[10px] leading-4 ${st.tone}`}>{st.label}</span>
                        {modeBadge && (
                          <span className="rounded-[2px] border border-hairline px-1.5 text-[10px] leading-4 text-ink-secondary">
                            {modeBadge}
                          </span>
                        )}
                        <span className="exif-mono min-w-0 flex-1 truncate text-[11px] text-ink-primary" title={targetLabel}>
                          {targetLabel}
                        </span>
                        <span className="exif-mono shrink-0 text-[10px] text-ink-muted">{formatJobTime(r.createdAt)}</span>
                        {r.status === "queued" && (
                          <button
                            type="button"
                            disabled={busy !== null}
                            aria-label={`取消任务 ${r.id}`}
                            onClick={() => void run(`cancel:${r.id}`, () => cancelJob(r.id))}
                            className={`h-5 ${SMALL_BUTTON}`}
                          >
                            取消
                          </button>
                        )}
                      </div>
                      <div className="flex items-baseline justify-between gap-2 text-[11px]">
                        <span className="exif-mono truncate text-ink-secondary">{r.stage ?? "—"}</span>
                        <span className="exif-mono shrink-0 text-ink-secondary">
                          {r.done} / {r.total}
                        </span>
                      </div>
                      <div aria-hidden="true" className="h-[2px] w-full overflow-hidden bg-hairline">
                        <div
                          className={`h-full ${r.status === "failed" ? "bg-reject-hard" : r.status === "running" ? "bg-pick" : "bg-ink-secondary/60"}`}
                          style={{ width: `${pct.toFixed(1)}%` }}
                        />
                      </div>
                      {r.error ? (
                        <p className="break-words text-[11px] text-reject-hard">{r.error}</p>
                      ) : (
                        r.message && <p className="truncate text-[11px] text-ink-muted">{r.message}</p>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        </div>
      </aside>
    </div>
  );
}
