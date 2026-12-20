/** Every keyboard shortcut of the light table, grouped by what it acts on. */
import { X } from "lucide-react";
import { useEffect } from "react";

import { useDarkroom } from "../state/useDarkroomStore";

export const SHORTCUT_GROUPS: readonly { title: string; items: readonly (readonly [string, string])[] }[] = [
  {
    title: "浏览与视图",
    items: [
      ["←/→", "上一张 / 下一张"],
      ["G", "网格视图"],
      ["L/Enter", "灯箱视图"],
      ["C", "并排对比"],
      ["Tab", "收起 / 展开侧栏"],
      ["/", "聚焦语义搜索"],
      ["?", "快捷键一览"],
    ],
  },
  {
    title: "标记与筛选",
    items: [
      ["P", "保留"],
      ["X", "标废"],
      ["U", "未定"],
      ["0–5", "我的星级"],
      ["A", "采纳 AI 建议"],
      ["N", "下一张待复核"],
    ],
  },
  {
    title: "光学检视",
    items: [
      ["Z", "1:1 放大"],
      ["E", "峰值对焦"],
      ["K", "切换场景类别"],
    ],
  },
  {
    title: "HDR 暗房",
    items: [
      ["H", "开启/关闭 HDR 暗房面板"],
      ["\\", "HDR / SDR 分屏对比（HDR 面板内）"],
    ],
  },
];

export function ShortcutsModal() {
  const { shortcutsModalOpen, setShortcutsModalOpen } = useDarkroom();

  useEffect(() => {
    if (!shortcutsModalOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        setShortcutsModalOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [shortcutsModalOpen, setShortcutsModalOpen]);

  if (!shortcutsModalOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-6">
      <div
        aria-hidden="true"
        data-testid="shortcuts-backdrop"
        className="absolute inset-0 bg-black/60"
        onClick={() => setShortcutsModalOpen(false)}
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-label="键盘快捷键"
        className="relative w-[560px] max-w-full rounded-[2px] border border-hairline-strong bg-panel"
      >
        <div className="flex h-11 items-center justify-between border-b border-hairline px-4">
          <h2 className="text-[13px] font-medium text-ink-primary">键盘快捷键</h2>
          <button
            type="button"
            aria-label="关闭"
            onClick={() => setShortcutsModalOpen(false)}
            className="rounded-[3px] p-1 text-ink-muted hover:bg-control-hover hover:text-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring"
          >
            <X size={15} />
          </button>
        </div>
        <div className="grid grid-cols-2 gap-x-6 gap-y-4 p-4">
          {SHORTCUT_GROUPS.map((g) => (
            <section key={g.title} className="space-y-1.5">
              <h3 className="text-[11px] tracking-[0.06em] text-ink-muted">{g.title}</h3>
              <dl className="space-y-1">
                {g.items.map(([key, label]) => (
                  <div key={key} className="flex items-center justify-between gap-3">
                    <dt className="text-[12px] text-ink-secondary">{label}</dt>
                    <dd>
                      <kbd className="exif-mono rounded-[2px] border border-hairline-strong bg-control px-1.5 text-[11px] leading-5 text-ink-primary">
                        {key}
                      </kbd>
                    </dd>
                  </div>
                ))}
              </dl>
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}
