/**
 * The jobs drawer: the manual "scan and process" form (cull or ingest_only) and the live job
 * queue, the polled job list overlaid with the latest SSE progress of each job.
 */
import { LoaderCircle, ScanSearch, X } from "lucide-react";
import { useEffect, useMemo, useState, type FormEvent } from "react";

import type { JobMode, JobStatus } from "../api/types";
import { useDarkroom } from "../state/useDarkroomStore";

const FOCUS_RING = "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";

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

const STATUS_META: Record<JobStatus, { label: string; tone: string }> = {
  queued: { label: "排队中", tone: "border-hairline-strong text-ink-secondary" },
  running: { label: "运行中", tone: "border-pick/40 text-pick" },
  done: { label: "已完成", tone: "border-hairline text-ink-muted" },
  failed: { label: "失败", tone: "border-reject-hard/40 text-reject-hard" },
  cancelled: { label: "已取消", tone: "border-hairline text-ink-muted" },
};

interface QueueRow {
  id: string;
  status: JobStatus;
  mode: JobMode | null;
  targetDir: string | null;
  stage: string | null;
  done: number;
  total: number;
  message: string | null;
  error: string | null;
  createdAt: string | null;
}

function pad(n: number): string {
  return String(n).padStart(2, "0");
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
  const { jobsDrawerOpen, setJobsDrawerOpen, selectedShoot, photos, jobs, liveJobEvents, triggerScan } = useDarkroom();
  const [targetDir, setTargetDir] = useState("");
  const [mode, setMode] = useState<JobMode>("cull");
  const [retryFailed, setRetryFailed] = useState(false);
  const [submitting, setSubmitting] = useState(false);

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

  const rows = useMemo<QueueRow[]>(() => {
    const known = new Set(jobs.map((j) => j.id));
    const out: QueueRow[] = jobs.map((j) => {
      const ev = liveJobEvents[j.id];
      return {
        id: j.id,
        status: ev?.job_status ?? j.status,
        mode: j.mode,
        targetDir: j.target_dir,
        stage: ev?.stage ?? j.stage_current,
        done: ev?.done ?? j.done_count,
        total: ev?.total ?? j.total_count,
        message: ev?.message || null,
        error: j.error,
        createdAt: j.created_at,
      };
    });
    // events of jobs the list has not caught up with yet go on top
    const fresh = Object.values(liveJobEvents)
      .filter((ev) => !known.has(ev.job_id))
      .map<QueueRow>((ev) => ({
        id: ev.job_id,
        status: ev.job_status,
        mode: null,
        targetDir: null,
        stage: ev.stage,
        done: ev.done,
        total: ev.total,
        message: ev.message || null,
        error: null,
        createdAt: null,
      }));
    return [...fresh, ...out];
  }, [jobs, liveJobEvents]);

  if (!jobsDrawerOpen) return null;

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    setSubmitting(true);
    try {
      await triggerScan({ target_dir: targetDir.trim() || null, mode, retry_failed: retryFailed });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <div data-testid="jobs-backdrop" aria-hidden="true" className="absolute inset-0 bg-black/50" onClick={() => setJobsDrawerOpen(false)} />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="扫描与任务"
        className="relative flex h-full w-[420px] max-w-[92vw] flex-col border-l border-hairline bg-panel"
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
          <form onSubmit={(e) => void onSubmit(e)} className="space-y-3 border-b border-hairline p-4">
            <h3 className="text-[12px] font-medium text-ink-secondary">手动扫描并处理</h3>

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
                    className={`h-8 shrink-0 rounded-[3px] border border-hairline px-2 text-[11px] text-ink-secondary hover:bg-control-hover hover:text-ink-primary ${FOCUS_RING}`}
                  >
                    填入当前场次
                  </button>
                )}
              </div>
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

            <label className="flex items-center gap-2 text-[12px] text-ink-secondary">
              <input
                type="checkbox"
                checked={retryFailed}
                onChange={(e) => setRetryFailed(e.target.checked)}
                className="accent-[#ededee]"
              />
              重跑此前失败的阶段 <span className="exif-mono text-[10px] text-ink-muted">(retry_failed)</span>
            </label>

            <button
              type="submit"
              disabled={submitting}
              className={`inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-[3px] border border-hairline-strong bg-control text-[12px] text-ink-primary hover:bg-control-hover disabled:opacity-50 ${FOCUS_RING}`}
            >
              {submitting ? <LoaderCircle size={13} className="animate-spin" /> : <ScanSearch size={13} />}
              开始扫描入队
            </button>
          </form>

          <section aria-label="实时任务队列" className="space-y-2 p-4">
            <div className="flex items-baseline justify-between">
              <h3 className="text-[12px] font-medium text-ink-secondary">实时任务队列</h3>
              <span className="exif-mono text-[11px] text-ink-muted">{rows.length}</span>
            </div>
            {rows.length === 0 ? (
              <p className="py-6 text-center text-[11px] text-ink-muted">还没有任务</p>
            ) : (
              <ul className="space-y-1.5">
                {rows.map((r) => {
                  const st = STATUS_META[r.status];
                  const pct = r.total > 0 ? Math.min(100, (100 * r.done) / r.total) : r.status === "done" ? 100 : 0;
                  return (
                    <li key={r.id} data-testid={`job-${r.id}`} className="space-y-1.5 rounded-[2px] border border-hairline bg-surface/60 p-2.5">
                      <div className="flex items-center gap-1.5">
                        <span className={`rounded-[2px] border px-1.5 text-[10px] leading-4 ${st.tone}`}>{st.label}</span>
                        {r.mode && (
                          <span className="rounded-[2px] border border-hairline px-1.5 text-[10px] leading-4 text-ink-secondary">
                            {MODE_LABEL[r.mode]}
                          </span>
                        )}
                        <span className="exif-mono min-w-0 flex-1 truncate text-[11px] text-ink-primary" title={r.targetDir ?? "全库"}>
                          {r.targetDir ?? "全库"}
                        </span>
                        <span className="exif-mono shrink-0 text-[10px] text-ink-muted">{formatJobTime(r.createdAt)}</span>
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
