import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useEffect } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "../../api/client";
import type {
  JobEvent,
  JobRecord,
  LibraryFolderItem,
  LibraryFoldersResponse,
  LibraryYearGroup,
  ScanResponse,
} from "../../api/types";
import { DarkroomProvider, useDarkroom } from "../../state/useDarkroomStore";
import { JobsDrawer } from "../JobsDrawer";
import { ToastStack } from "../ToastStack";

// Every network call of the store and the drawer is a mock.
vi.mock("../../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../api/client")>();
  return {
    ...actual,
    listShoots: vi.fn(),
    listPhotos: vi.fn(),
    getShootOptions: vi.fn(),
    listJobs: vi.fn(),
    listPendingLrRejects: vi.fn(),
    subscribeJobEvents: vi.fn(),
    startScan: vi.fn(),
    listLibraryFolders: vi.fn(),
    cancelJob: vi.fn(),
    cancelQueuedJobs: vi.fn(),
    prefetchPhotoNeighbors: vi.fn(),
  };
});

function folder(rel_dir: string, over: Partial<LibraryFolderItem> = {}): LibraryFolderItem {
  const [year, shoot] = rel_dir.includes("/") ? (rel_dir.split("/") as [string, string]) : ["其他", rel_dir];
  return {
    rel_dir,
    year,
    shoot,
    file_count: 100,
    raw_count: 100,
    dng_count: 0,
    indexed_count: 0,
    culled_count: 0,
    status: "new",
    active_job_status: null,
    ...over,
  };
}

function yearGroup(year: string, folders: LibraryFolderItem[], over: Partial<LibraryYearGroup> = {}): LibraryYearGroup {
  return {
    year,
    folder_count: folders.length,
    file_count: folders.reduce((n, f) => n + f.file_count, 0),
    pending_count: folders.filter((f) => f.status !== "culled").length,
    folders,
    ...over,
  };
}

function library(years: LibraryYearGroup[], over: Partial<LibraryFoldersResponse> = {}): LibraryFoldersResponse {
  return {
    target_dir: null,
    order: "desc",
    total_folders: years.reduce((n, y) => n + y.folder_count, 0),
    total_files: years.reduce((n, y) => n + y.file_count, 0),
    pending_folders: years.reduce((n, y) => n + y.pending_count, 0),
    years,
    ...over,
  };
}

const LIBRARY = library([
  yearGroup("2025", [folder("2025/2025-05-17", { file_count: 3420, indexed_count: 3420, culled_count: 3420, status: "culled" })]),
  yearGroup("2024", [
    folder("2024/2024-07-11", { file_count: 240, indexed_count: 120, status: "partial" }),
    folder("2024/2024-03-02", { file_count: 80, indexed_count: 80, status: "indexed" }),
    folder("2024/2024-01-20", { active_job_status: "queued" }),
    folder("2024/2024-01-05", { active_job_status: "running" }),
    folder("2024/2024-01-01"),
  ]),
  yearGroup("其他", [folder("misc-scans")]),
]);

function job(id: string, over: Partial<JobRecord> = {}): JobRecord {
  return {
    id,
    job_type: "scan",
    target_dir: null,
    mode: "cull",
    status: "done",
    stage_current: null,
    done_count: 0,
    total_count: 0,
    error: null,
    created_at: "2026-12-06T10:00:00Z",
    started_at: null,
    finished_at: null,
    ...over,
  };
}

function scanResponse(over: Partial<ScanResponse> = {}): ScanResponse {
  return { job_id: "0123456789abcdef", status: "queued", target_dir: null, retry_failed: false, mode: "cull", ...over };
}

let emitJobEvent: (ev: JobEvent) => void = () => {};

beforeEach(() => {
  vi.clearAllMocks();
  emitJobEvent = () => {};
  vi.mocked(api.listShoots).mockResolvedValue([]);
  vi.mocked(api.listPhotos).mockResolvedValue({ items: [], limit: 400, offset: 0, next_offset: null });
  vi.mocked(api.listJobs).mockResolvedValue([]);
  vi.mocked(api.listPendingLrRejects).mockResolvedValue([]);
  vi.mocked(api.subscribeJobEvents).mockImplementation((onEvent, onConnectionChange) => {
    emitJobEvent = onEvent;
    onConnectionChange?.(true);
    return () => {};
  });
  vi.mocked(api.listLibraryFolders).mockResolvedValue(LIBRARY);
  vi.mocked(api.startScan).mockResolvedValue(scanResponse());
});

function Opener() {
  const { setJobsDrawerOpen } = useDarkroom();
  useEffect(() => setJobsDrawerOpen(true), [setJobsDrawerOpen]);
  return null;
}

/** The open drawer, once the store's first job list is in. */
async function openDrawer(): Promise<HTMLElement> {
  render(
    <DarkroomProvider>
      <Opener />
      <JobsDrawer />
      <ToastStack />
    </DarkroomProvider>,
  );
  const drawer = await screen.findByRole("dialog", { name: "扫描与任务" });
  await waitFor(() => expect(api.listJobs).toHaveBeenCalled());
  return drawer;
}

describe("JobsDrawer folder tree", () => {
  it("loads the folders on open and renders the year groups with their counts", async () => {
    const drawer = await openDrawer();
    const y2024 = await within(drawer).findByTestId("year-2024");
    expect(api.listLibraryFolders).toHaveBeenCalledWith({ order: "desc" });

    expect(y2024).toHaveTextContent("5 场 · 620 张 · 未处理 5");
    expect(within(drawer).getByTestId("year-2025")).toHaveTextContent("1 场 · 3,420 张 · 未处理 0");
    expect(within(drawer).getByText("7 场 · 4,140 张 · 未处理 6")).toBeInTheDocument();
    expect(within(drawer).getByRole("button", { name: /一键入队全部未处理/ })).toHaveTextContent("（6 个目录）");

    // years start collapsed
    expect(within(drawer).queryByTestId("folder-2024/2024-07-11")).not.toBeInTheDocument();
    // a fully culled year has nothing to queue while done folders are skipped
    expect(within(within(drawer).getByTestId("year-2025")).getByRole("button", { name: "整年入队" })).toBeDisabled();
    // the group of loose folders is not a directory of its own
    expect(within(within(drawer).getByTestId("year-其他")).getByRole("button", { name: "整年入队" })).toBeDisabled();
  });

  it("queues every unprocessed folder with one click and refreshes the tree", async () => {
    vi.mocked(api.startScan).mockResolvedValue(
      scanResponse({ job_ids: ["a", "b", "c"], split_by_shoot: true, queued_count: 3, skipped_count: 2 }),
    );
    const drawer = await openDrawer();
    await within(drawer).findByTestId("year-2024");
    const loads = vi.mocked(api.listLibraryFolders).mock.calls.length;

    fireEvent.click(within(drawer).getByRole("button", { name: /一键入队全部未处理/ }));
    await waitFor(() =>
      expect(api.startScan).toHaveBeenCalledWith({
        target_dir: null,
        mode: "cull",
        split_by_shoot: true,
        order: "desc",
        skip_done: true,
        retry_failed: false,
      }),
    );
    expect(await screen.findByText("已按年份-日期拆分入队 3 个目录（跳过 2 个已完成）")).toBeInTheDocument();
    await waitFor(() => expect(vi.mocked(api.listLibraryFolders).mock.calls.length).toBeGreaterThan(loads));
  });

  it("passes the mode, order and switches of the header to the one-click scan", async () => {
    const drawer = await openDrawer();
    await within(drawer).findByTestId("year-2024");

    fireEvent.click(within(drawer).getByRole("radio", { name: /仅归档索引/ }));
    fireEvent.click(within(drawer).getByRole("button", { name: "按年份-日期正序" }));
    fireEvent.click(within(drawer).getByRole("checkbox", { name: "跳过已完成目录" }));
    fireEvent.click(within(drawer).getByRole("checkbox", { name: /retry_failed/ }));

    const all = within(drawer).getByRole("button", { name: /一键按日期入队全部目录/ });
    expect(all).toHaveTextContent("（7 个目录）");
    fireEvent.click(all);
    await waitFor(() =>
      expect(api.startScan).toHaveBeenCalledWith({
        target_dir: null,
        mode: "ingest_only",
        split_by_shoot: true,
        order: "asc",
        skip_done: false,
        retry_failed: true,
      }),
    );
  });

  it("disables the one-click scan when every folder is culled, and shows the all-done answer as info", async () => {
    vi.mocked(api.listLibraryFolders).mockResolvedValue(
      library([yearGroup("2025", [folder("2025/2025-05-17", { status: "culled" })])]),
    );
    vi.mocked(api.startScan).mockResolvedValue(
      scanResponse({ job_id: null, job_ids: [], status: "skipped", split_by_shoot: true, queued_count: 0, skipped_count: 1 }),
    );
    const drawer = await openDrawer();
    await within(drawer).findByTestId("year-2025");
    const all = within(drawer).getByRole("button", { name: /一键入队全部未处理/ });
    expect(all).toBeDisabled();

    // a culled folder is already indexed too, so ingest_only with skipDone stays disabled;
    // manual split scan still surfaces the server's all-done answer as info
    fireEvent.click(within(drawer).getByRole("radio", { name: /仅归档索引/ }));
    expect(all).toBeDisabled();
    fireEvent.click(within(drawer).getByRole("button", { name: /开始扫描入队/ }));

    const toast = (await screen.findByText("全部 1 个目录已处理完成，无需重复入队")).closest("[role]") as HTMLElement;
    expect(toast).toHaveAttribute("role", "status");
    expect(screen.queryByText("提交扫描失败")).not.toBeInTheDocument();
  });

  it("adapts pending folder counts and button disablement when switching between cull and ingest_only", async () => {
    const drawer = await openDrawer();
    const y2024 = await within(drawer).findByTestId("year-2024");
    const all = within(drawer).getByRole("button", { name: /一键入队全部未处理/ });

    // LIBRARY has 1 culled (2025), 1 indexed + 4 new/partial (2024), 1 new (其他)
    expect(y2024).toHaveTextContent("5 场 · 620 张 · 未处理 5");
    expect(within(drawer).getByText("7 场 · 4,140 张 · 未处理 6")).toBeInTheDocument();
    expect(all).toHaveTextContent("（6 个目录）");
    expect(within(y2024).getByRole("button", { name: "整年入队" })).toBeEnabled();
    expect(all).toBeEnabled();

    // Switching to ingest_only excludes already-indexed folders (2024/2024-03-02)
    fireEvent.click(within(drawer).getByRole("radio", { name: /仅归档索引/ }));
    expect(y2024).toHaveTextContent("5 场 · 620 张 · 未处理 4");
    expect(within(drawer).getByText("7 场 · 4,140 张 · 未处理 5")).toBeInTheDocument();
    expect(all).toHaveTextContent("（5 个目录）");
    expect(within(y2024).getByRole("button", { name: "整年入队" })).toBeEnabled();
    expect(all).toBeEnabled();

    // Switch back to cull restores full cull pending counts
    fireEvent.click(within(drawer).getByRole("radio", { name: /完整废片初筛/ }));
    expect(y2024).toHaveTextContent("5 场 · 620 张 · 未处理 5");
    expect(within(drawer).getByText("7 场 · 4,140 张 · 未处理 6")).toBeInTheDocument();
    expect(all).toHaveTextContent("（6 个目录）");
  });

  it("disables year and bulk enqueue buttons in ingest_only mode when every folder is at least indexed", async () => {
    vi.mocked(api.listLibraryFolders).mockResolvedValue(
      library([
        yearGroup("2025", [folder("2025/2025-05-17", { status: "culled" })]),
        yearGroup("2024", [folder("2024/2024-03-02", { status: "indexed" })]),
      ]),
    );
    const drawer = await openDrawer();
    const y2024 = await within(drawer).findByTestId("year-2024");
    const yearBtn = within(y2024).getByRole("button", { name: "整年入队" });
    const all = within(drawer).getByRole("button", { name: /一键入队全部未处理/ });

    // In cull mode, the indexed 2024 folder still needs culling
    expect(y2024).toHaveTextContent("1 场 · 100 张 · 未处理 1");
    expect(within(drawer).getByText("2 场 · 200 张 · 未处理 1")).toBeInTheDocument();
    expect(all).toHaveTextContent("（1 个目录）");
    expect(yearBtn).toBeEnabled();
    expect(all).toBeEnabled();

    // In ingest_only mode with skipDone checked, indexed + culled means 0 pending
    fireEvent.click(within(drawer).getByRole("radio", { name: /仅归档索引/ }));
    expect(y2024).toHaveTextContent("1 场 · 100 张 · 未处理 0");
    expect(within(drawer).getByText("2 场 · 200 张 · 未处理 0")).toBeInTheDocument();
    expect(all).toHaveTextContent("（0 个目录）");
    expect(yearBtn).toBeDisabled();
    expect(all).toBeDisabled();
  });

  it("queues a whole year split by date", async () => {
    const drawer = await openDrawer();
    const y2024 = await within(drawer).findByTestId("year-2024");
    fireEvent.click(within(y2024).getByRole("button", { name: "整年入队" }));
    await waitFor(() =>
      expect(api.startScan).toHaveBeenCalledWith({
        target_dir: "2024",
        mode: "cull",
        split_by_shoot: true,
        order: "desc",
        skip_done: true,
        retry_failed: false,
      }),
    );
  });

  it("expands a year into its date folders with status pills and scans a single one", async () => {
    const drawer = await openDrawer();
    const y2024 = await within(drawer).findByTestId("year-2024");
    const toggle = within(y2024).getByRole("button", { name: /^2024/ });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");

    const partial = within(y2024).getByTestId("folder-2024/2024-07-11");
    expect(partial).toHaveTextContent("2024-07-11");
    expect(partial).toHaveTextContent("240 张 · 120/240");
    expect(partial).toHaveTextContent("部分");
    expect(within(y2024).getByTestId("folder-2024/2024-03-02")).toHaveTextContent("已索引");
    expect(within(y2024).getByTestId("folder-2024/2024-01-20")).toHaveTextContent("排队中");
    expect(within(y2024).getByTestId("folder-2024/2024-01-05")).toHaveTextContent("运行中");
    expect(within(y2024).getByTestId("folder-2024/2024-01-01")).toHaveTextContent("未扫描");

    fireEvent.click(within(drawer).getByTestId("year-2025").querySelector("button")!);
    expect(within(drawer).getByTestId("folder-2025/2025-05-17")).toHaveTextContent("已初筛");

    fireEvent.click(within(partial).getByRole("button", { name: "扫描 2024/2024-07-11" }));
    await waitFor(() =>
      expect(api.startScan).toHaveBeenCalledWith({
        target_dir: "2024/2024-07-11",
        mode: "cull",
        split_by_shoot: false,
        retry_failed: false,
      }),
    );

    fireEvent.click(toggle);
    expect(within(drawer).queryByTestId("folder-2024/2024-07-11")).not.toBeInTheDocument();
  });

  it("re-queries the folders when the order changes and on a manual refresh", async () => {
    const drawer = await openDrawer();
    await within(drawer).findByTestId("year-2024");
    const asc = within(drawer).getByRole("button", { name: "按年份-日期正序" });
    const desc = within(drawer).getByRole("button", { name: "最新优先" });
    expect(desc).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(asc);
    await waitFor(() => expect(api.listLibraryFolders).toHaveBeenLastCalledWith({ order: "asc" }));
    expect(asc).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(desc);
    await waitFor(() => expect(api.listLibraryFolders).toHaveBeenLastCalledWith({ order: "desc" }));

    await waitFor(() => expect(within(drawer).getByRole("button", { name: "刷新目录" })).toBeEnabled());
    const loads = vi.mocked(api.listLibraryFolders).mock.calls.length;
    fireEvent.click(within(drawer).getByRole("button", { name: "刷新目录" }));
    await waitFor(() => expect(vi.mocked(api.listLibraryFolders).mock.calls.length).toBe(loads + 1));
  });

  it("keeps the manual form usable when the folder list fails", async () => {
    vi.mocked(api.listLibraryFolders).mockRejectedValue(new api.ApiError(404, "Not Found"));
    const drawer = await openDrawer();
    expect(await within(drawer).findByText(/目录列表暂不可用（Not Found）/)).toBeInTheDocument();
    expect(within(drawer).getByRole("button", { name: /一键入队全部未处理/ })).toBeDisabled();

    fireEvent.change(within(drawer).getByLabelText(/目标目录/), { target: { value: "2024" } });
    fireEvent.click(within(drawer).getByRole("button", { name: /开始扫描入队/ }));
    await waitFor(() =>
      expect(api.startScan).toHaveBeenCalledWith({
        target_dir: "2024",
        mode: "cull",
        retry_failed: false,
        split_by_shoot: true,
        order: "desc",
        skip_done: true,
      }),
    );
  });

  it("shows the empty library message", async () => {
    vi.mocked(api.listLibraryFolders).mockResolvedValue(library([]));
    const drawer = await openDrawer();
    expect(await within(drawer).findByText("媒体库下还没有年份-日期目录")).toBeInTheDocument();
    expect(within(drawer).getByRole("button", { name: /一键入队全部未处理/ })).toBeDisabled();
  });
});

describe("JobsDrawer queue cancellation", () => {
  const queue = [
    job("q1", { status: "queued", target_dir: "2024/2024-07-11" }),
    job("q2", { status: "queued", target_dir: "2024/2024-03-02" }),
    job("r1", { status: "running", target_dir: "2024/2024-01-05" }),
  ];

  it("cancels one queued job and refreshes the tree", async () => {
    vi.mocked(api.listJobs).mockResolvedValue(queue);
    vi.mocked(api.cancelJob).mockImplementation(async (id) => {
      vi.mocked(api.listJobs).mockResolvedValue([job("q1", { status: "cancelled" }), queue[1]!, queue[2]!]);
      return job(id, { status: "cancelled", target_dir: "2024/2024-07-11" });
    });
    const drawer = await openDrawer();
    const q1 = await within(drawer).findByTestId("job-q1");
    // only a queued job can be cancelled
    expect(within(within(drawer).getByTestId("job-r1")).queryByRole("button", { name: /取消/ })).not.toBeInTheDocument();
    expect(within(drawer).getByRole("button", { name: "取消全部排队 (2)" })).toBeInTheDocument();
    await within(drawer).findByTestId("year-2024");
    const loads = vi.mocked(api.listLibraryFolders).mock.calls.length;

    fireEvent.click(within(q1).getByRole("button", { name: "取消任务 q1" }));
    await waitFor(() => expect(api.cancelJob).toHaveBeenCalledWith("q1"));
    await waitFor(() => expect(q1).toHaveTextContent("已取消"));
    expect(within(q1).queryByRole("button", { name: /取消/ })).not.toBeInTheDocument();
    expect(within(drawer).getByRole("button", { name: "取消全部排队 (1)" })).toBeInTheDocument();
    expect(await screen.findByText("已取消排队任务")).toBeInTheDocument();
    await waitFor(() => expect(vi.mocked(api.listLibraryFolders).mock.calls.length).toBeGreaterThan(loads));
  });

  it("cancels every queued job at once", async () => {
    vi.mocked(api.listJobs).mockResolvedValue(queue);
    vi.mocked(api.cancelQueuedJobs).mockImplementation(async () => {
      vi.mocked(api.listJobs).mockResolvedValue([
        job("q1", { status: "cancelled" }),
        job("q2", { status: "cancelled" }),
        queue[2]!,
      ]);
      return { cancelled_count: 2, job_ids: ["q1", "q2"] };
    });
    const drawer = await openDrawer();
    fireEvent.click(await within(drawer).findByRole("button", { name: "取消全部排队 (2)" }));
    await waitFor(() => expect(api.cancelQueuedJobs).toHaveBeenCalledTimes(1));
    expect(await screen.findByText("已取消 2 个排队任务")).toBeInTheDocument();
    await waitFor(() => expect(within(drawer).queryByRole("button", { name: /取消全部排队/ })).not.toBeInTheDocument());
    expect(within(drawer).getByTestId("job-r1")).toHaveTextContent("运行中");
  });

  it("reports a failed cancel and has no bulk button without queued jobs", async () => {
    vi.mocked(api.listJobs).mockResolvedValue([queue[0]!]);
    vi.mocked(api.cancelJob).mockImplementation(async () => {
      vi.mocked(api.listJobs).mockResolvedValue([job("q1", { status: "running" })]);
      throw new api.ApiError(409, "job is running");
    });
    const drawer = await openDrawer();
    const q1 = await within(drawer).findByTestId("job-q1");
    fireEvent.click(within(q1).getByRole("button", { name: "取消任务 q1" }));
    const toast = (await screen.findByText("取消任务失败")).closest("[role=alert]") as HTMLElement;
    expect(toast).toHaveTextContent("job is running");
    await waitFor(() => expect(q1).toHaveTextContent("运行中"));
    expect(within(drawer).queryByRole("button", { name: /取消全部排队/ })).not.toBeInTheDocument();
  });
});

describe("JobsDrawer live SSE queue handling", () => {
  it("renders hdr_export jobs with HDR 导出 badge and 批量 Ultra HDR target instead of 初筛 / 全库", async () => {
    vi.mocked(api.listJobs).mockResolvedValue([
      job("hdr-job-1", {
        job_type: "hdr_export",
        target_dir: null,
        mode: "cull",
        status: "running",
        stage_current: "hdr_export",
        done_count: 2,
        total_count: 5,
      }),
    ]);
    const drawer = await openDrawer();
    const knownRow = await within(drawer).findByTestId("job-hdr-job-1");
    expect(within(knownRow).getByText("HDR 导出")).toBeInTheDocument();
    const target = within(knownRow).getByText("批量 Ultra HDR");
    expect(target).toHaveAttribute("title", "批量 Ultra HDR");
    expect(within(knownRow).queryByText("初筛")).not.toBeInTheDocument();
    expect(within(knownRow).queryByText("全库")).not.toBeInTheDocument();

    // Unhydrated SSE event with stage === "hdr_export" also shows HDR 导出 / 批量 Ultra HDR
    act(() => {
      emitJobEvent({
        job_id: "hdr-live-9999",
        status: "running",
        stage: "hdr_export",
        done: 1,
        total: 3,
        message: "",
        job_status: "running",
      });
    });
    const freshRow = await within(drawer).findByTestId("job-hdr-live-9999");
    expect(within(freshRow).getByText("HDR 导出")).toBeInTheDocument();
    expect(within(freshRow).getByText("批量 Ultra HDR")).toBeInTheDocument();
    expect(within(freshRow).queryByText("初筛")).not.toBeInTheDocument();
    expect(within(freshRow).queryByText("全库")).not.toBeInTheDocument();
  });

  it("labels unhydrated SSE events with their short job id rather than 全库, while real full-library jobs keep 全库", async () => {
    vi.mocked(api.listJobs).mockResolvedValue([
      job("full-lib-1234", { status: "running", target_dir: null }),
    ]);
    const drawer = await openDrawer();
    const knownRow = await within(drawer).findByTestId("job-full-lib-1234");
    const knownLabel = within(knownRow).getByText("全库");
    expect(knownLabel).toHaveAttribute("title", "全库");

    act(() => {
      emitJobEvent({
        job_id: "abcdef12-3456-7890",
        status: "running",
        stage: "decode_half",
        done: 3,
        total: 10,
        message: "",
        job_status: "running",
      });
    });

    const freshRow = await within(drawer).findByTestId("job-abcdef12-3456-7890");
    const freshLabel = within(freshRow).getByText("任务 abcdef12");
    expect(freshLabel).toHaveAttribute("title", "任务 abcdef12");
    expect(within(freshRow).queryByText("全库")).not.toBeInTheDocument();
  });

  it("polls listJobs once for an unknown running job and once on done, ignoring repeated running ticks", async () => {
    vi.mocked(api.listJobs).mockResolvedValue([]);
    await openDrawer();
    expect(api.listJobs).toHaveBeenCalledTimes(1);
    expect(api.listJobs).toHaveBeenCalledWith(200);

    vi.useFakeTimers();
    try {
      act(() => {
        emitJobEvent({
          job_id: "unknown-job-123456",
          status: "running",
          stage: "decode_half",
          done: 1,
          total: 10,
          message: "",
          job_status: "running",
        });
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(600);
      });
      expect(api.listJobs).toHaveBeenCalledTimes(2);

      // Subsequent running ticks for the same unknown job_id must not re-trigger listJobs
      act(() => {
        emitJobEvent({
          job_id: "unknown-job-123456",
          status: "running",
          stage: "decode_half",
          done: 2,
          total: 10,
          message: "",
          job_status: "running",
        });
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(600);
      });
      act(() => {
        emitJobEvent({
          job_id: "unknown-job-123456",
          status: "running",
          stage: "cull",
          done: 5,
          total: 10,
          message: "",
          job_status: "running",
        });
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(600);
      });
      expect(api.listJobs).toHaveBeenCalledTimes(2);

      // Terminal event triggers listJobs once again
      act(() => {
        emitJobEvent({
          job_id: "unknown-job-123456",
          status: "succeeded",
          stage: null,
          done: 10,
          total: 10,
          message: "",
          job_status: "done",
        });
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(600);
      });
      expect(api.listJobs).toHaveBeenCalledTimes(3);
    } finally {
      vi.useRealTimers();
    }
  });
});
