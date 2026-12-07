/**
 * The two-track cleanup drawer. Nothing is ever deleted: track 1 queues rejects for the
 * RawSelectBridge Lightroom plug-in to flag, track 2 moves files into `_trash` atomically and
 * keeps every move of the session one click away from being restored.
 */
import { ArrowUpRight, RotateCcw, Trash2, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { formatBytes, type PhotoFile, type PhotoView } from "../api/types";
import { useDarkroom } from "../state/useDarkroomStore";

const FOCUS_RING = "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";
const CARD = "space-y-2 rounded-[2px] border border-hairline bg-surface/60 p-3";
const PRIMARY = `inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-[3px] border border-hairline-strong bg-control text-[12px] text-ink-primary hover:bg-control-hover disabled:opacity-40 ${FOCUS_RING}`;
const QUIET = `inline-flex h-7 items-center gap-1 rounded-[3px] border border-hairline px-2 text-[11px] text-ink-secondary hover:bg-control-hover hover:text-ink-primary disabled:opacity-40 ${FOCUS_RING}`;

type Track = "lr" | "trash";

function inLibrary(f: PhotoFile): boolean {
  return f.is_present && f.trash_orig_rel_path === null && !f.rel_path.startsWith("_trash/");
}

function pad(n: number): string {
  return String(n).padStart(2, "0");
}

function formatQueuedAt(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

interface Batch {
  photos: number;
  paths: string[];
  bytes: number;
}

function batchOf(photos: readonly PhotoView[], pick: (p: PhotoView) => readonly PhotoFile[]): Batch {
  const paths: string[] = [];
  let bytes = 0;
  let n = 0;
  for (const p of photos) {
    const files = pick(p);
    if (!files.length) continue;
    n += 1;
    for (const f of files) {
      paths.push(f.rel_path);
      bytes += f.size_bytes;
    }
  }
  return { photos: n, paths, bytes };
}

export function CleanupDrawer() {
  const {
    cleanupDrawerOpen,
    setCleanupDrawerOpen,
    photos,
    pendingLrRejects,
    enqueueLrRejects,
    moveFilesToTrash,
    reloadPhotos,
    trashUndoStack,
    restoreTrashEntry,
  } = useDarkroom();
  const [track, setTrack] = useState<Track>("lr");
  const [includeAi, setIncludeAi] = useState(false);
  const [confirmRejected, setConfirmRejected] = useState(false);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!cleanupDrawerOpen) {
      setConfirmRejected(false);
      return;
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        setCleanupDrawerOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cleanupDrawerOpen, setCleanupDrawerOpen]);

  const rejected = useMemo(() => photos.filter((p) => p.user_pick === -1), [photos]);
  const aiUnreviewed = useMemo(() => photos.filter((p) => p.user_pick === 0 && p.deletable), [photos]);
  const lrIds = useMemo(
    () => [...rejected, ...(includeAi ? aiUnreviewed : [])].map((p) => p.id),
    [rejected, aiUnreviewed, includeAi],
  );
  const rejectedBatch = useMemo(() => batchOf(rejected, (p) => p.files.filter(inLibrary)), [rejected]);
  const companionBatch = useMemo(
    () =>
      batchOf(
        photos.filter((p) => p.has_companion_non_raw),
        (p) => p.files.filter((f) => inLibrary(f) && p.companion_non_raw.includes(f.rel_path)),
      ),
    [photos],
  );

  if (!cleanupDrawerOpen) return null;

  const run = async (fn: () => Promise<unknown>) => {
    if (busy) return;
    setBusy(true);
    try {
      await fn();
    } finally {
      setBusy(false);
    }
  };

  const trashBatch = (batch: Batch, label: string) =>
    run(async () => {
      if (await moveFilesToTrash(null, batch.paths, label)) await reloadPhotos();
    });

  const tabClass = (on: boolean) =>
    `flex-1 border-b-2 px-2 py-2 text-[12px] ${FOCUS_RING} ${
      on ? "border-active-ring text-ink-primary" : "border-transparent text-ink-secondary hover:text-ink-primary"
    }`;

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <div aria-hidden="true" data-testid="cleanup-backdrop" className="absolute inset-0 bg-black/50" onClick={() => setCleanupDrawerOpen(false)} />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="安全双轨清理"
        className="relative flex h-full w-[460px] max-w-[92vw] flex-col border-l border-hairline bg-panel"
      >
        <div className="flex shrink-0 items-start justify-between gap-3 border-b border-hairline px-4 py-3">
          <div className="space-y-0.5">
            <h2 className="text-[13px] font-medium text-ink-primary">安全双轨清理</h2>
            <p className="text-[11px] text-ink-muted">绝不物理删除原片：仅 Lightroom 标旗或原子移入 _trash</p>
          </div>
          <button
            type="button"
            aria-label="关闭"
            onClick={() => setCleanupDrawerOpen(false)}
            className={`rounded-[3px] p-1 text-ink-muted hover:bg-control-hover hover:text-ink-primary ${FOCUS_RING}`}
          >
            <X size={15} />
          </button>
        </div>

        <div role="tablist" className="flex shrink-0 border-b border-hairline px-2">
          <button type="button" role="tab" aria-selected={track === "lr"} onClick={() => setTrack("lr")} className={tabClass(track === "lr")}>
            轨 1 · Lightroom 标废同步
          </button>
          <button type="button" role="tab" aria-selected={track === "trash"} onClick={() => setTrack("trash")} className={tabClass(track === "trash")}>
            轨 2 · _trash 软移动回收站
          </button>
        </div>

        <div role="tabpanel" className="darkroom-scroll min-h-0 flex-1 space-y-3 overflow-y-auto p-4">
          {track === "lr" ? (
            <>
              <p className="exif-mono text-[10px] text-ink-muted">RawSelectBridge.lrplugin</p>
              <div className={CARD}>
                <div className="flex items-baseline justify-between">
                  <span className="text-[12px] text-ink-primary">已手动标废</span>
                  <span className="exif-mono text-[12px] text-reject-hard">{rejected.length} 张</span>
                </div>
                <label className="flex items-center gap-2 text-[11px] text-ink-secondary">
                  <input
                    type="checkbox"
                    checked={includeAi}
                    disabled={aiUnreviewed.length === 0}
                    onChange={(e) => setIncludeAi(e.target.checked)}
                    className="accent-[#ededee]"
                  />
                  同时包含 AI 建议删除（未手动复核）的 <span className="exif-mono">{aiUnreviewed.length}</span> 张
                </label>
                <button
                  type="button"
                  disabled={busy || lrIds.length === 0}
                  onClick={() => void run(() => enqueueLrRejects(lrIds))}
                  className={PRIMARY}
                >
                  <ArrowUpRight size={13} />
                  推送 {lrIds.length} 张至 Lightroom 同步队列
                </button>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-baseline justify-between">
                  <span className="text-[12px] text-ink-secondary">待 Lightroom 同步</span>
                  <span className="exif-mono text-[11px] text-ink-muted">{pendingLrRejects.length}</span>
                </div>
                {pendingLrRejects.length === 0 ? (
                  <p className="py-3 text-center text-[11px] text-ink-muted">队列为空</p>
                ) : (
                  <ul className="darkroom-scroll max-h-64 space-y-0.5 overflow-y-auto rounded-[2px] border border-hairline p-1.5">
                    {pendingLrRejects.map((r) => (
                      <li key={r.id} title={r.target_rel_path} className="flex items-baseline justify-between gap-2 text-[11px]">
                        <span className="exif-mono min-w-0 truncate text-ink-secondary">{r.target_rel_path}</span>
                        <span className="exif-mono shrink-0 text-ink-muted">{formatQueuedAt(r.queued_at)}</span>
                      </li>
                    ))}
                  </ul>
                )}
                <p className="text-[11px] leading-snug text-ink-muted">
                  在 Lightroom Classic 执行「图库 → 增效工具额外功能 → RawSelect：同步废片标旗 (X)」后即可按 X 批量移除
                </p>
              </div>
            </>
          ) : (
            <>
              <div className={CARD}>
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-[12px] text-ink-primary">已标废照片原片</span>
                  <span className="exif-mono text-[11px] text-ink-secondary">
                    {rejectedBatch.photos} 张 · {rejectedBatch.paths.length} 个文件 · {formatBytes(rejectedBatch.bytes)}
                  </span>
                </div>
                {confirmRejected ? (
                  <div className="flex items-center gap-1.5">
                    <span className="flex-1 text-[11px] text-reject-hard">
                      确认将 {rejectedBatch.paths.length} 个文件移入 _trash？
                    </span>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        setConfirmRejected(false);
                        void trashBatch(rejectedBatch, `已标废 ${rejectedBatch.photos} 张原片`);
                      }}
                      className={`${QUIET} border-reject-hard/50 text-reject-hard`}
                    >
                      确认移入
                    </button>
                    <button type="button" onClick={() => setConfirmRejected(false)} className={QUIET}>
                      取消
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    disabled={busy || rejectedBatch.paths.length === 0}
                    onClick={() => setConfirmRejected(true)}
                    className={PRIMARY}
                  >
                    <Trash2 size={13} />
                    移入 _trash
                  </button>
                )}
              </div>

              <div className={CARD}>
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-[12px] text-ink-primary">伴生非 RAW 文件 (JPG/HEIF)</span>
                  <span className="exif-mono text-[11px] text-ink-secondary">
                    {companionBatch.paths.length} 个文件 · {formatBytes(companionBatch.bytes)}
                  </span>
                </div>
                <button
                  type="button"
                  disabled={busy || companionBatch.paths.length === 0}
                  onClick={() => void trashBatch(companionBatch, `伴生非RAW ${companionBatch.paths.length} 个文件`)}
                  className={PRIMARY}
                >
                  <Trash2 size={13} />
                  清理伴生非RAW至 _trash
                </button>
              </div>

              <div className="space-y-1.5">
                <h3 className="text-[12px] text-ink-secondary">本次会话移入记录（随时一键恢复）</h3>
                {trashUndoStack.length === 0 ? (
                  <p className="py-3 text-center text-[11px] text-ink-muted">本次会话还没有移入回收站的文件</p>
                ) : (
                  <ul className="space-y-1">
                    {[...trashUndoStack].reverse().map((entry) => (
                      <li
                        key={entry.id}
                        data-testid={`undo-${entry.id}`}
                        title={entry.moved.map((m) => m.rel_path).join("\n")}
                        className="flex items-center gap-2 rounded-[2px] border border-hairline px-2 py-1.5"
                      >
                        <span className="min-w-0 flex-1 truncate text-[11px] text-ink-primary">{entry.label}</span>
                        <span className="exif-mono shrink-0 text-[11px] text-ink-muted">{entry.moved.length} 个文件</span>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => void run(() => restoreTrashEntry(entry.id))}
                          className={QUIET}
                        >
                          <RotateCcw size={11} />
                          恢复原位
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}
