/**
 * The left rail: every shoot with its preview-cache coverage, and the diagnostic summary of the
 * loaded photos (tier distribution and the shoot's ignore_eyes switch) pinned below.
 */
import { RefreshCw } from "lucide-react";

import { useDarkroom } from "../state/useDarkroomStore";

const FOCUS_RING = "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";

const ROW = `flex w-full flex-col gap-1 border-l-2 px-3 py-1.5 text-left ${FOCUS_RING}`;
const ROW_ON = "border-active-ring bg-surface text-ink-primary";
const ROW_OFF = "border-transparent text-ink-secondary hover:bg-surface/60 hover:text-ink-primary";

export function ShootSidebar() {
  const {
    leftRailOpen,
    shoots,
    shootsLoading,
    shootsError,
    selectedShoot,
    setSelectedShoot,
    refreshAll,
    counts,
    shootOptions,
    toggleIgnoreEyes,
  } = useDarkroom();

  if (!leftRailOpen) return null;

  const totalPhotos = shoots.reduce((n, s) => n + s.photo_count, 0);
  const tiers = [
    { key: "keep", label: "保留", n: counts.keep, bar: "bg-pick", ink: "text-pick" },
    { key: "review_suspect", label: "复核", n: counts.review_suspect, bar: "bg-suspect", ink: "text-suspect" },
    { key: "reject_dup", label: "次优", n: counts.reject_dup, bar: "bg-reject-dup", ink: "text-reject-dup" },
    { key: "reject_hard", label: "删废", n: counts.reject_hard, bar: "bg-reject-hard", ink: "text-reject-hard" },
  ] as const;
  const culled = tiers.reduce((n, t) => n + t.n, 0);
  const ignoreEyes = shootOptions?.ignore_eyes ?? false;

  return (
    <aside aria-label="拍摄场次" className="flex min-h-0 w-[232px] shrink-0 flex-col border-r border-hairline bg-panel">
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-hairline px-3">
        <div className="flex items-baseline gap-2">
          <span className="text-[12px] font-medium text-ink-primary">拍摄场次</span>
          <span className="exif-mono text-[11px] text-ink-muted">{shoots.length}</span>
        </div>
        <button
          type="button"
          aria-label="刷新"
          title="刷新场次、照片与任务"
          onClick={() => void refreshAll()}
          className={`rounded-[3px] p-1 text-ink-muted hover:bg-control-hover hover:text-ink-primary ${FOCUS_RING}`}
        >
          <RefreshCw size={13} className={shootsLoading ? "animate-spin" : undefined} />
        </button>
      </div>

      <div className="darkroom-scroll min-h-0 flex-1 overflow-y-auto py-1.5">
        <button
          type="button"
          aria-current={selectedShoot === null ? "true" : undefined}
          onClick={() => setSelectedShoot(null)}
          className={`${ROW} ${selectedShoot === null ? ROW_ON : ROW_OFF}`}
        >
          <span className="flex items-baseline justify-between gap-2">
            <span className="text-[12px]">全部场次</span>
            <span className="exif-mono text-[11px] text-ink-muted">{totalPhotos}</span>
          </span>
        </button>

        {shootsError && (
          <p role="alert" className="px-3 py-2 text-[11px] text-reject-hard">
            场次加载失败：{shootsError}
          </p>
        )}

        {shoots.map((s) => {
          const on = selectedShoot === s.shoot;
          const coverage = s.photo_count > 0 ? Math.min(1, s.preview_count / s.photo_count) : 0;
          return (
            <button
              key={s.shoot}
              type="button"
              data-testid={`shoot-${s.shoot}`}
              aria-current={on ? "true" : undefined}
              title={s.shoot}
              onClick={() => setSelectedShoot(s.shoot)}
              className={`${ROW} ${on ? ROW_ON : ROW_OFF}`}
            >
              <span className="flex items-baseline justify-between gap-2">
                <span className="exif-mono min-w-0 truncate text-[12px]">{s.shoot}</span>
                <span className="exif-mono shrink-0 text-[10px] text-ink-muted" title="预览缓存 / 照片">
                  {s.preview_count} / {s.photo_count}
                </span>
              </span>
              <span aria-hidden="true" className="block h-[2px] w-full overflow-hidden bg-hairline">
                <span className="block h-full bg-ink-secondary/60" style={{ width: `${(coverage * 100).toFixed(1)}%` }} />
              </span>
            </button>
          );
        })}
      </div>

      <section aria-label="场次诊断概况" className="shrink-0 space-y-2.5 border-t border-hairline bg-surface/60 p-3">
        <div className="flex items-baseline justify-between">
          <span className="text-[11px] text-ink-secondary">场次诊断概况</span>
          <span className="exif-mono text-[11px] text-ink-muted">{counts.total} 张</span>
        </div>

        <div aria-hidden="true" className="flex h-1 w-full overflow-hidden rounded-[1px] bg-hairline">
          {culled > 0 &&
            tiers.map((t) =>
              t.n > 0 ? <span key={t.key} className={t.bar} style={{ width: `${(100 * t.n) / culled}%` }} /> : null,
            )}
        </div>

        <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
          {tiers.map((t) => (
            <div key={t.key} data-testid={`dist-${t.key}`} className="flex items-baseline justify-between">
              <dt className="flex items-center gap-1.5 text-[11px] text-ink-secondary">
                <span aria-hidden="true" className={`h-1.5 w-1.5 rounded-full ${t.bar}`} />
                {t.label}
              </dt>
              <dd className={`exif-mono text-[11px] ${t.n > 0 ? t.ink : "text-ink-muted"}`}>{t.n}</dd>
            </div>
          ))}
        </dl>

        {selectedShoot !== null && (
          <div className="space-y-1 border-t border-hairline pt-2.5">
            <button
              type="button"
              role="switch"
              aria-checked={ignoreEyes}
              onClick={() => void toggleIgnoreEyes()}
              className={`flex w-full items-center justify-between gap-2 rounded-[3px] text-left text-[12px] text-ink-primary ${FOCUS_RING}`}
            >
              <span>
                忽略闭眼判废 <span className="exif-mono text-[10px] text-ink-muted">ignore_eyes</span>
              </span>
              <span
                aria-hidden="true"
                className={`relative h-4 w-7 shrink-0 rounded-[3px] border ${
                  ignoreEyes ? "border-hairline-strong bg-control" : "border-hairline bg-stage"
                }`}
              >
                <span
                  className={`absolute top-[2px] h-2.5 w-2.5 rounded-[2px] transition-[left] ${
                    ignoreEyes ? "left-[13px] bg-ink-primary" : "left-[2px] bg-ink-muted"
                  }`}
                />
              </span>
            </button>
            <p className="text-[10px] text-ink-muted">副机位/抓拍开启 · 瞬时重算</p>
          </div>
        )}
      </section>
    </aside>
  );
}
