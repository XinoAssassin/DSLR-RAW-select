/**
 * The darkroom light table: the command bar over the shoot rail, the stage (grid, loupe or
 * compare) and the optical inspector, with the drawers, shortcuts modal and toasts on top.
 */
import { RotateCcw } from "lucide-react";
import { Component, useRef, type ErrorInfo, type ReactNode } from "react";

import { CleanupDrawer } from "./components/CleanupDrawer";
import { CompareView } from "./components/CompareView";
import { InspectorPanel } from "./components/InspectorPanel";
import { JobsDrawer } from "./components/JobsDrawer";
import { LoupeView } from "./components/LoupeView";
import { ShootSidebar } from "./components/ShootSidebar";
import { ShortcutsModal } from "./components/ShortcutsModal";
import { ToastStack } from "./components/ToastStack";
import { TopBar } from "./components/TopBar";
import { VirtualGrid } from "./components/VirtualGrid";
import { useHotkeys } from "./hooks/useHotkeys";
import { DarkroomProvider, useDarkroom } from "./state/useDarkroomStore";

interface ErrorBoundaryState {
  error: Error | null;
}

/** Catches a render crash and offers a reload instead of a blank page. */
export class DarkroomErrorBoundary extends Component<{ children?: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("RawSelect darkroom crashed", error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div role="alert" className="flex h-screen w-screen items-center justify-center bg-stage p-6 text-ink-primary">
        <div className="w-[440px] max-w-full space-y-4 rounded-[2px] border border-hairline-strong bg-panel p-5">
          <div className="space-y-1">
            <h1 className="text-[13px] font-medium">灯箱遇到了意外错误</h1>
            <p className="text-[12px] text-ink-secondary">
              标记都已保存在索引中，重新加载即可继续筛选。原片与 Lightroom 目录未被改动。
            </p>
          </div>
          <pre className="exif-mono max-h-40 overflow-auto rounded-[2px] border border-hairline bg-stage p-2 text-[11px] whitespace-pre-wrap text-ink-muted">
            {error.message || String(error)}
          </pre>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="inline-flex h-8 items-center gap-1.5 rounded-[3px] border border-hairline-strong bg-control px-3 text-[12px] text-ink-primary hover:bg-control-hover focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-active-ring"
          >
            <RotateCcw size={13} />
            重新加载
          </button>
        </div>
      </div>
    );
  }
}

function DarkroomShell() {
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  useHotkeys({ searchInputRef });
  const { viewMode, hdrStudioOpen } = useDarkroom();

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-stage text-ink-primary">
      <TopBar searchInputRef={searchInputRef} />
      <div className="flex min-h-0 flex-1 overflow-hidden">
        <ShootSidebar />
        <main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-stage">
          {viewMode === "grid" && <VirtualGrid />}
          {viewMode === "loupe" && <LoupeView />}
          {viewMode === "compare" && <CompareView />}
        </main>
        {/* the HDR Studio docks its own panel on the right of the loupe */}
        {!hdrStudioOpen && <InspectorPanel />}
      </div>
      <JobsDrawer />
      <CleanupDrawer />
      <ShortcutsModal />
      <ToastStack />
    </div>
  );
}

export function App() {
  return (
    <DarkroomErrorBoundary>
      <DarkroomProvider>
        <DarkroomShell />
      </DarkroomProvider>
    </DarkroomErrorBoundary>
  );
}

export default App;
