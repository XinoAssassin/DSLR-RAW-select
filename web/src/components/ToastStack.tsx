/** The quiet toast stack in the bottom-right corner; trash moves carry an inline undo. */
import { X } from "lucide-react";

import { useDarkroom, type ToastKind } from "../state/useDarkroomStore";

const ACCENT: Record<ToastKind, string> = {
  success: "bg-pick",
  error: "bg-reject-hard",
  info: "bg-active-ring",
};

const FOCUS_RING = "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring";

export function ToastStack() {
  const { toasts, dismissToast, restoreTrashEntry } = useDarkroom();
  if (!toasts.length) return null;

  return (
    <div aria-live="polite" className="fixed bottom-4 right-4 z-50 w-[340px] max-w-[calc(100vw-2rem)] space-y-2">
      {toasts.map((t) => (
        <div
          key={t.id}
          role={t.kind === "error" ? "alert" : "status"}
          className="relative flex items-start gap-2 overflow-hidden rounded-[2px] border border-hairline bg-panel py-2 pl-3.5 pr-2 shadow-lg shadow-black/40"
        >
          <span aria-hidden="true" className={`absolute inset-y-0 left-0 w-[2px] ${ACCENT[t.kind]}`} />
          <div className="min-w-0 flex-1">
            <p className="text-[12px] text-ink-primary">{t.text}</p>
            {t.detail && <p className="exif-mono mt-0.5 break-words text-[11px] text-ink-muted">{t.detail}</p>}
          </div>
          {t.undoEntryId !== undefined && (
            <button
              type="button"
              onClick={() => {
                const entryId = t.undoEntryId!;
                dismissToast(t.id);
                void restoreTrashEntry(entryId);
              }}
              className={`shrink-0 rounded-[3px] border border-hairline-strong px-2 text-[11px] leading-5 text-ink-primary hover:bg-control-hover ${FOCUS_RING}`}
            >
              撤销
            </button>
          )}
          <button
            type="button"
            aria-label="关闭通知"
            onClick={() => dismissToast(t.id)}
            className={`shrink-0 rounded-[3px] p-0.5 text-ink-muted hover:text-ink-primary ${FOCUS_RING}`}
          >
            <X size={13} />
          </button>
        </div>
      ))}
    </div>
  );
}
