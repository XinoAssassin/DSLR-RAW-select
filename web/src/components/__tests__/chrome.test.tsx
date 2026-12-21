import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createRef, type ReactElement } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "../../api/client";
import type { JobEvent, JobRecord, MarkRequest, PhotoFile, PhotoView } from "../../api/types";
import { renderPeakingOverlay } from "../../lib/focusPeaking";
import { DarkroomProvider, useDarkroom } from "../../state/useDarkroomStore";
import { CleanupDrawer } from "../CleanupDrawer";
import { InspectorPanel } from "../InspectorPanel";
import { JobsDrawer } from "../JobsDrawer";
import { ShootSidebar } from "../ShootSidebar";
import { ShortcutsModal } from "../ShortcutsModal";
import { ToastStack } from "../ToastStack";
import { TopBar } from "../TopBar";

// Every network call of the store is a mock; the pure URL builders stay real.
vi.mock("../../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../api/client")>();
  return {
    ...actual,
    listShoots: vi.fn(),
    listPhotos: vi.fn(),
    getShootOptions: vi.fn(),
    setShootOptions: vi.fn(),
    setSceneCategory: vi.fn(),
    listJobs: vi.fn(),
    listPendingLrRejects: vi.fn(),
    subscribeJobEvents: vi.fn(),
    markPhoto: vi.fn(),
    searchPhotos: vi.fn(),
    startScan: vi.fn(),
    listLibraryFolders: vi.fn(),
    cancelJob: vi.fn(),
    cancelQueuedJobs: vi.fn(),
    moveToTrash: vi.fn(),
    restoreFromTrash: vi.fn(),
    enqueueLrRejects: vi.fn(),
    prefetchPhotoNeighbors: vi.fn(),
  };
});

// jsdom has no 2D canvas: the overlay renderer is observed, not run.
vi.mock("../../lib/focusPeaking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../lib/focusPeaking")>();
  return { ...actual, renderPeakingOverlay: vi.fn(() => true), clearPeakingOverlay: vi.fn() };
});

const SHOOT = "2025-05-17";

function file(rel_path: string, over: Partial<PhotoFile> = {}): PhotoFile {
  const ext = rel_path.slice(rel_path.lastIndexOf(".")).toLowerCase();
  return {
    rel_path,
    ext,
    file_kind: ext === ".arw" ? "raw_native" : ext === ".dng" ? "dng_lr_or_native" : "companion_non_raw",
    size_bytes: 42_300_000,
    mtime_epoch: 1747461802,
    is_present: true,
    trash_orig_rel_path: null,
    ...over,
  };
}

function makePhoto(id: number, over: Partial<PhotoView> = {}): PhotoView {
  const stem = `DSC0${1000 + id}`;
  return {
    id,
    shoot: SHOOT,
    rel_dir: `2025/${SHOOT}`,
    stem,
    capture_time: "2025-05-17T14:03:22+08:00",
    capture_epoch: 1747461802 + id,
    orient: 1,
    preview_cs: "adobe_rgb",
    preview_source_kind: "raw_native",
    thumb_key: `thumbs/aa/bb/${"a".repeat(15)}${id}_thumb.jpg`,
    preview_orig_key: `previews/aa/bb/${"b".repeat(15)}${id}_orig.jpg`,
    preview_srgb_key: null,
    focus_crop_key: `crops/aa/bb/${"c".repeat(15)}${id}_crop.jpg`,
    focus_crop_box: { cx: 2000, cy: 1000, w: 768, h: 768, src_w: 3976, src_h: 2652, source: "face" },
    status: "ingested",
    in_trash: false,
    model_preview_key: null,
    display_source_kind: "raw_native",
    model_source_kind: "raw_native",
    diagnostic_source_kind: "libraw_half",
    tone_family: "camera_arw",
    raw_health: "ok",
    preview_pipeline_ver: 1,
    files: [file(`2025/${SHOOT}/${stem}.ARW`)],
    pixel_rel_path: `2025/${SHOOT}/${stem}.ARW`,
    lr_sync_rel_path: null,
    has_redundant_arw_dng_pair: false,
    companion_non_raw: [],
    has_companion_non_raw: false,
    user_pick: 0,
    user_stars: null,
    accepted_suggestion: false,
    cull: null,
    scene_category: "portrait",
    group_id: null,
    tier: "keep",
    deletable: false,
    model_stars: 3,
    quality_pct: 0.5,
    reasons: [],
    scene_id: "s1",
    category_manual: false,
    exif: null,
    exif_summary: { shutter_s: 0.004, f_number: 2.8, iso: 400, focal_35mm: 85, camera_model: "ILCE-7RM3" },
    main_face: null,
    ...over,
  };
}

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

function setPhotos(photos: PhotoView[]) {
  vi.mocked(api.listPhotos).mockResolvedValue({ items: photos, limit: 400, offset: 0, next_offset: null });
}

/** The SSE handler the store subscribed with; tests push job events through it. */
let emitJobEvent: (ev: JobEvent) => void = () => {};

beforeEach(() => {
  vi.clearAllMocks();
  emitJobEvent = () => {};
  vi.mocked(api.listShoots).mockResolvedValue([
    { shoot: SHOOT, photo_count: 3, preview_count: 3, first_capture_epoch: null, last_capture_epoch: null },
    { shoot: "2025-06-01", photo_count: 40, preview_count: 10, first_capture_epoch: null, last_capture_epoch: null },
  ]);
  vi.mocked(api.getShootOptions).mockImplementation(async (shoot) => ({ shoot, ignore_eyes: false, options: {} }));
  vi.mocked(api.listJobs).mockResolvedValue([]);
  vi.mocked(api.listPendingLrRejects).mockResolvedValue([]);
  vi.mocked(api.subscribeJobEvents).mockImplementation((onEvent, onConnectionChange) => {
    emitJobEvent = onEvent;
    onConnectionChange?.(true);
    return () => {};
  });
  vi.mocked(api.markPhoto).mockImplementation(async (photoId: number, body: MarkRequest) => ({
    photo_id: photoId,
    user_pick: body.user_pick ?? 0,
    user_stars: body.user_stars ?? null,
    accepted_suggestion: false,
    updated_at: null,
  }));
  setPhotos([
    makePhoto(1, { tier: "reject_hard", deletable: true, reasons: ["misfocus_subject"] }),
    makePhoto(2, { tier: "review_suspect", reasons: ["eyes_suspect"] }),
    makePhoto(3),
  ]);
});

/** Shows the store fields the chrome is expected to drive. */
function Probe() {
  const { viewMode, activePhotoId, loupeZoom1to1, photos, filterPreset, selectedShoot, peaking } = useDarkroom();
  return (
    <div
      data-testid="probe"
      data-view-mode={viewMode}
      data-active={activePhotoId ?? ""}
      data-zoom={String(loupeZoom1to1)}
      data-loaded={photos.length}
      data-filter={filterPreset}
      data-shoot={selectedShoot ?? ""}
      data-peaking={String(peaking.enabled)}
    />
  );
}

function probe(): HTMLElement {
  return screen.getByTestId("probe");
}

async function renderInStore(ui: ReactElement, expectedPhotos = 3) {
  render(
    <DarkroomProvider>
      <Probe />
      {ui}
    </DarkroomProvider>,
  );
  await waitFor(() => expect(probe().dataset.loaded).toBe(String(expectedPhotos)));
  await waitFor(() => expect(probe().dataset.active).not.toBe(""));
}

// ---------------------------------------------------------------------------

describe("TopBar", () => {
  it("renders the view mode switcher and switches modes", async () => {
    await renderInStore(<TopBar />);
    const modes = screen.getByRole("group", { name: "视图模式" });
    const grid = within(modes).getByRole("button", { name: /网格/ });
    expect(grid).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("RAWSELECT")).toBeInTheDocument();
    expect(screen.getByTestId("sse-indicator")).toHaveAttribute("title", "实时任务通道已连接");

    fireEvent.click(within(modes).getByRole("button", { name: /灯箱/ }));
    expect(probe().dataset.viewMode).toBe("loupe");
    // the thumbnail slider only belongs to the grid
    expect(screen.queryByLabelText("缩略图大小")).not.toBeInTheDocument();

    fireEvent.click(within(modes).getByRole("button", { name: /对比/ }));
    expect(probe().dataset.viewMode).toBe("compare");
    fireEvent.click(grid);
    expect(screen.getByLabelText("缩略图大小")).toBeInTheDocument();
  });

  it("submits a semantic search through the given input ref and clears it", async () => {
    vi.mocked(api.searchPhotos).mockResolvedValue({
      query: "sunset portrait",
      model: "siglip2",
      items: [{ ...makePhoto(3), score: 0.31 }],
    });
    const ref = createRef<HTMLInputElement>();
    await renderInStore(<TopBar searchInputRef={ref} />);

    const input = screen.getByRole("searchbox", { name: "语义搜索" });
    expect(ref.current).toBe(input);
    fireEvent.change(input, { target: { value: "sunset portrait" } });
    fireEvent.submit(screen.getByRole("search"));

    await waitFor(() =>
      expect(api.searchPhotos).toHaveBeenCalledWith({ q: "sunset portrait", shoot: SHOOT, limit: 80 }),
    );
    expect(await screen.findByText("搜索命中 1 张")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "清除搜索" }));
    expect(screen.getByTestId("result-count")).toHaveTextContent("显示 3 / 3 张");
    expect(input).toHaveValue("");
  });

  it("switches filter preset pills with their live counts", async () => {
    await renderInStore(<TopBar />);
    const deletable = screen.getByTestId("filter-deletable");
    expect(deletable).toHaveTextContent("建议删除1");
    expect(screen.getByTestId("filter-all")).toHaveTextContent("全部3");
    expect(screen.getByTestId("filter-suspect")).toHaveTextContent("疑似复核1");

    fireEvent.click(deletable);
    expect(probe().dataset.filter).toBe("deletable");
    expect(deletable).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("result-count")).toHaveTextContent("显示 1 / 3 张");
  });

  it("jumps to the next frame to review", async () => {
    await renderInStore(<TopBar />);
    expect(probe().dataset.active).toBe("1");
    fireEvent.click(screen.getByRole("button", { name: /下一张待复核/ }));
    expect(probe().dataset.active).toBe("2");
  });

  it("shows the live running job count from the list and SSE", async () => {
    vi.mocked(api.listJobs).mockResolvedValue([job("a", { status: "queued" }), job("old")]);
    await renderInStore(<TopBar />);
    expect(await screen.findByTestId("jobs-active-count")).toHaveTextContent("1");

    act(() =>
      emitJobEvent({
        job_id: "b",
        status: "running",
        stage: "decode_half",
        done: 5,
        total: 10,
        message: "",
        job_status: "running",
      }),
    );
    expect(screen.getByTestId("jobs-active-count")).toHaveTextContent("2 · 50%");

    act(() =>
      emitJobEvent({ job_id: "a", status: "succeeded", stage: null, done: 0, total: 0, message: "", job_status: "done" }),
    );
    expect(screen.getByTestId("jobs-active-count")).toHaveTextContent(/^1/);
  });

  it("shows the rejected count on the cleanup button", async () => {
    setPhotos([makePhoto(1, { user_pick: -1 }), makePhoto(2, { user_pick: -1 }), makePhoto(3)]);
    await renderInStore(<TopBar />);
    expect(screen.getByTestId("cleanup-count")).toHaveTextContent("2");
  });

  it("immediately updates the pending LR counter when the active photo is picked or unflagged", async () => {
    setPhotos([makePhoto(1, { user_pick: -1 }), makePhoto(2, { user_pick: -1 })]);
    vi.mocked(api.listPendingLrRejects).mockResolvedValue([
      {
        id: 10,
        photo_id: 1,
        target_rel_path: `2025/${SHOOT}/DSC01001.ARW`,
        action: "reject",
        queued_at: "2026-12-06T10:00:00Z",
        synced_at: null,
      },
      {
        id: 11,
        photo_id: 2,
        target_rel_path: `2025/${SHOOT}/DSC01002.ARW`,
        action: "reject",
        queued_at: "2026-12-06T10:00:00Z",
        synced_at: null,
      },
    ]);

    function SelectSecond() {
      const { setActivePhotoId } = useDarkroom();
      return <button onClick={() => setActivePhotoId(2)}>select-2</button>;
    }

    await renderInStore(
      <>
        <SelectSecond />
        <TopBar />
        <InspectorPanel />
      </>,
      2,
    );

    const cleanupBtn = screen.getByRole("button", { name: /清理 \/ 同步/ });
    await waitFor(() => expect(cleanupBtn).toHaveAttribute("title", "已标废 2 张 · Lightroom 待同步 2 张"));
    expect(screen.getByTestId("cleanup-count")).toHaveTextContent("2");
    expect(api.listPendingLrRejects).toHaveBeenCalledTimes(1);

    const marks = screen.getByRole("group", { name: "标记" });
    fireEvent.click(within(marks).getByRole("button", { name: /保留/ }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(1, { user_pick: 1 }));
    await waitFor(() => expect(cleanupBtn).toHaveAttribute("title", "已标废 1 张 · Lightroom 待同步 1 张"));
    expect(screen.getByTestId("cleanup-count")).toHaveTextContent("1");
    expect(api.listPendingLrRejects).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByText("select-2"));
    await waitFor(() => expect(probe().dataset.active).toBe("2"));
    fireEvent.click(within(screen.getByRole("group", { name: "标记" })).getByRole("button", { name: /未定/ }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(2, { user_pick: 0 }));
    await waitFor(() => expect(cleanupBtn).toHaveAttribute("title", "已标废 0 张 · Lightroom 待同步 0 张"));
    expect(screen.queryByTestId("cleanup-count")).not.toBeInTheDocument();
    expect(api.listPendingLrRejects).toHaveBeenCalledTimes(1);
  });
});

// ---------------------------------------------------------------------------

describe("ShootSidebar", () => {
  it("lists shoots with coverage and selects one", async () => {
    await renderInStore(<ShootSidebar />);
    expect(screen.getByText("全部场次").closest("button")).toHaveTextContent("43");
    const current = screen.getByTestId(`shoot-${SHOOT}`);
    expect(current).toHaveAttribute("aria-current", "true");
    expect(current).toHaveClass("border-active-ring");

    const other = screen.getByTestId("shoot-2025-06-01");
    expect(other).toHaveTextContent("10 / 40");
    fireEvent.click(other);
    expect(probe().dataset.shoot).toBe("2025-06-01");
    await waitFor(() => expect(api.listPhotos).toHaveBeenLastCalledWith({ shoot: "2025-06-01", limit: 400, offset: 0 }));
    expect(other).toHaveAttribute("aria-current", "true");
    await waitFor(() => expect(probe().dataset.loaded).toBe("3"));

    fireEvent.click(screen.getByText("全部场次"));
    expect(probe().dataset.shoot).toBe("");
    await waitFor(() => expect(api.listPhotos).toHaveBeenLastCalledWith({ shoot: null, limit: 400, offset: 0 }));
    await waitFor(() => expect(probe().dataset.loaded).toBe("3"));
    // ignore_eyes belongs to one shoot
    expect(screen.queryByRole("switch")).not.toBeInTheDocument();
  });

  it("renders the tier distribution counts", async () => {
    setPhotos([
      makePhoto(1, { tier: "reject_hard" }),
      makePhoto(2, { tier: "reject_dup" }),
      makePhoto(3, { tier: "reject_dup" }),
      makePhoto(4, { tier: "keep" }),
    ]);
    await renderInStore(<ShootSidebar />, 4);
    expect(screen.getByTestId("dist-keep")).toHaveTextContent("保留1");
    expect(screen.getByTestId("dist-review_suspect")).toHaveTextContent("复核0");
    expect(screen.getByTestId("dist-reject_dup")).toHaveTextContent("次优2");
    expect(screen.getByTestId("dist-reject_hard")).toHaveTextContent("删废1");
  });

  it("toggles ignore_eyes for the selected shoot", async () => {
    vi.mocked(api.setShootOptions).mockResolvedValue({
      shoot: SHOOT,
      ignore_eyes: true,
      options: { ignore_eyes: "1" },
      counts: { photos: 3, deletable: 1 },
      recull_ms: 12,
    });
    await renderInStore(<ShootSidebar />);
    const sw = screen.getByRole("switch", { name: /忽略闭眼判废/ });
    await waitFor(() => expect(api.getShootOptions).toHaveBeenCalledWith(SHOOT));
    expect(sw).toHaveAttribute("aria-checked", "false");
    expect(screen.getByText("副机位/抓拍开启 · 瞬时重算")).toBeInTheDocument();

    fireEvent.click(sw);
    await waitFor(() => expect(api.setShootOptions).toHaveBeenCalledWith(SHOOT, true));
    await waitFor(() => expect(sw).toHaveAttribute("aria-checked", "true"));
  });

  it("renders nothing when the rail is closed", async () => {
    function Closer() {
      const { setLeftRailOpen } = useDarkroom();
      return <button onClick={() => setLeftRailOpen(false)}>close-left</button>;
    }
    await renderInStore(
      <>
        <Closer />
        <ShootSidebar />
      </>,
    );
    fireEvent.click(screen.getByText("close-left"));
    expect(screen.queryByText("拍摄场次")).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------

describe("InspectorPanel", () => {
  const jpg = `2025/${SHOOT}/DSC01001.JPG`;
  const inspected = makePhoto(1, {
    tier: "reject_hard",
    deletable: true,
    reasons: ["misfocus_subject", "worse_in_group"],
    model_stars: 2,
    quality_pct: 0.734,
    exif: {
      camera_make: "SONY",
      camera_model: "ILCE-7RM3",
      lens_model: "FE 85mm F1.4 GM",
      focal_length_mm: 85,
      focal_35mm: 85,
      shutter_s: 0.004,
      f_number: 1.4,
      iso: 100,
      exposure_bias: 0,
      gps_lat: null,
      gps_lon: null,
      gps_alt: null,
      raw_width: 7952,
      raw_height: 5304,
    },
    main_face: {
      bbox_norm: [0.4, 0.2, 0.12, 0.18],
      det_score: 0.98,
      width_ratio: 0.123,
      blink_score: 0.214,
      ear_min: 0.2,
      eye_sharpness_min: 1.5,
      eye_sharpness_max: 2.1,
      face_count: 2,
    },
    files: [file(`2025/${SHOOT}/DSC01001.ARW`), file(jpg, { size_bytes: 8_000_000 })],
    companion_non_raw: [jpg],
    has_companion_non_raw: true,
    has_redundant_arw_dng_pair: true,
  });

  beforeEach(() => {
    setPhotos([inspected, makePhoto(2, { scene_id: null, scene_category: null })]);
    vi.mocked(api.setSceneCategory).mockResolvedValue({
      shoot: SHOOT,
      scene_id: "s1",
      category: "documentary",
      photos: 1,
      counts: { photos: 2, deletable: 1 },
      recull_ms: 8,
    });
    vi.mocked(api.moveToTrash).mockResolvedValue({
      moved: [{ rel_path: jpg, trash_rel_path: `_trash/${jpg}` }],
      photo: { ...inspected, companion_non_raw: [], has_companion_non_raw: false },
    });
    vi.mocked(api.restoreFromTrash).mockResolvedValue({ restored: [jpg] });
  });

  it("renders the EXIF summary, face diagnostics and files", async () => {
    await renderInStore(<InspectorPanel />, 2);
    const exif = screen.getByTestId("inspector-exif");
    for (const text of ["1/250s", "f/1.4", "ISO 100", "85mm", "ILCE-7RM3", "FE 85mm F1.4 GM", "2025-05-17 14:03:22", "Adobe RGB", "正常", "LibRaw 半尺寸"]) {
      expect(within(exif).getByText(text)).toBeInTheDocument();
    }
    const face = screen.getByTestId("inspector-face");
    expect(face).toHaveTextContent("2 张人脸");
    expect(face).toHaveTextContent("12.3%");
    expect(face).toHaveTextContent("0.21");
    expect(face).toHaveTextContent("1.50");

    expect(screen.getByText("建议删除")).toBeInTheDocument();
    expect(screen.getByText("73%")).toBeInTheDocument();
    expect(screen.getByText("模型 ★★")).toBeInTheDocument();
    expect(screen.getByText("人脸眼部")).toBeInTheDocument();
    expect(screen.getByText("ARW")).toBeInTheDocument();
    expect(screen.getByText("JPG")).toBeInTheDocument();
    expect(screen.getByText("含 ARW + DNG 双原片")).toBeInTheDocument();
  });

  it("renders Chinese reason chips with their hints", async () => {
    await renderInStore(<InspectorPanel />, 2);
    const chip = screen.getByText("主体失焦");
    expect(chip).toHaveAttribute("title", expect.stringContaining("主体"));
    expect(screen.getByText("同组次优")).toBeInTheDocument();
  });

  it("marks, stars and accepts the AI suggestion", async () => {
    await renderInStore(<InspectorPanel />, 2);
    const marks = screen.getByRole("group", { name: "标记" });
    fireEvent.click(within(marks).getByRole("button", { name: /保留/ }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(1, { user_pick: 1 }));

    fireEvent.click(screen.getByRole("button", { name: "4 星" }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(1, { user_stars: 4 }));
    await waitFor(() => expect(screen.getByRole("button", { name: "4 星" })).toHaveAttribute("aria-pressed", "true"));
    fireEvent.click(screen.getByRole("button", { name: "4 星" }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(1, { user_stars: 0 }));

    fireEvent.click(screen.getByRole("button", { name: /采纳 AI 建议/ }));
    await waitFor(() =>
      expect(api.markPhoto).toHaveBeenCalledWith(1, { user_pick: -1, accepted_suggestion: true }),
    );
  });

  it("switches the scene category", async () => {
    await renderInStore(<InspectorPanel />, 2);
    const group = screen.getByRole("group", { name: "场景类别" });
    expect(within(group).getByRole("button", { name: "人像" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("category-source")).toHaveTextContent("AI");

    fireEvent.click(within(group).getByRole("button", { name: "纪实" }));
    await waitFor(() => expect(api.setSceneCategory).toHaveBeenCalledWith(SHOOT, "s1", "documentary"));

    fireEvent.click(within(group).getByRole("button", { name: "风光" }));
    await waitFor(() => expect(api.setSceneCategory).toHaveBeenCalledWith(SHOOT, "s1", "landscape"));
  });

  it("disables the category control for a photo without a scene", async () => {
    function SelectSecond() {
      const { setActivePhotoId } = useDarkroom();
      return <button onClick={() => setActivePhotoId(2)}>select-2</button>;
    }
    await renderInStore(
      <>
        <SelectSecond />
        <InspectorPanel />
      </>,
      2,
    );
    fireEvent.click(screen.getByText("select-2"));
    const group = screen.getByRole("group", { name: "场景类别" });
    for (const label of ["人像", "纪实", "风光"]) {
      expect(within(group).getByRole("button", { name: label })).toBeDisabled();
    }
    expect(screen.queryByTestId("category-source")).not.toBeInTheDocument();
  });

  it("moves the companion non-RAW files to _trash", async () => {
    await renderInStore(<InspectorPanel />, 2);
    fireEvent.click(screen.getByRole("button", { name: /移出伴生非RAW至 _trash/ }));
    await waitFor(() => expect(api.moveToTrash).toHaveBeenCalledWith({ photo_id: 1, rel_paths: [jpg] }));
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /移出伴生非RAW至 _trash/ })).not.toBeInTheDocument(),
    );
  });

  it("opens the loupe at 1:1 from the focus crop and paints peaking on it", async () => {
    await renderInStore(<InspectorPanel />, 2);
    const crop = screen.getByTestId("inspector-focus-crop");
    const img = within(crop).getByRole("img");
    expect(img.getAttribute("src")).toMatch(/^\/api\/v1\/photos\/1\/focus-crop\?k=/);

    fireEvent.load(img);
    expect(renderPeakingOverlay).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /峰值/ }));
    expect(probe().dataset.peaking).toBe("true");
    expect(renderPeakingOverlay).toHaveBeenCalledWith(img, screen.getByTestId("inspector-peaking-canvas"), {
      color: "red",
      sensitivity: 55,
      opacity: 0.92,
    });
    fireEvent.click(screen.getByRole("button", { name: "峰值颜色：青" }));
    expect(renderPeakingOverlay).toHaveBeenLastCalledWith(img, expect.anything(), expect.objectContaining({ color: "cyan" }));

    fireEvent.click(crop);
    expect(probe().dataset.viewMode).toBe("loupe");
    expect(probe().dataset.zoom).toBe("true");
  });

  it("falls back when there is no focus crop, and asks for a photo when none is active", async () => {
    setPhotos([makePhoto(1, { focus_crop_key: null, focus_crop_box: null })]);
    await renderInStore(<InspectorPanel />, 1);
    expect(screen.getByText(/暂无 1:1 焦点切片/)).toBeInTheDocument();
    expect(screen.queryByTestId("inspector-focus-crop")).not.toBeInTheDocument();
  });

  it("shows the empty message without photos", async () => {
    setPhotos([]);
    render(
      <DarkroomProvider>
        <InspectorPanel />
      </DarkroomProvider>,
    );
    expect(await screen.findByText("选择一张照片查看光学检视信息")).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------

describe("JobsDrawer", () => {
  it("submits a scan with the ingest_only mode and a target directory", async () => {
    vi.mocked(api.startScan).mockResolvedValue({
      job_id: "0123456789abcdef",
      status: "queued",
      target_dir: "2026/2026-12-06",
      retry_failed: false,
      mode: "ingest_only",
    });
    await renderInStore(
      <>
        <TopBar />
        <JobsDrawer />
      </>,
    );
    expect(screen.queryByRole("dialog", { name: "扫描与任务" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /扫描 \/ 任务/ }));
    const drawer = screen.getByRole("dialog", { name: "扫描与任务" });

    const target = within(drawer).getByPlaceholderText("留空 = 全库增量扫描，如 2026/2026-12-06");
    fireEvent.click(within(drawer).getByRole("button", { name: "填入当前场次" }));
    expect(target).toHaveValue(`2025/${SHOOT}`);

    fireEvent.change(target, { target: { value: " 2026/2026-12-06 " } });
    fireEvent.click(within(drawer).getByRole("radio", { name: /仅归档索引/ }));
    fireEvent.click(within(drawer).getByRole("button", { name: /开始扫描入队/ }));

    await waitFor(() =>
      expect(api.startScan).toHaveBeenCalledWith({
        target_dir: "2026/2026-12-06",
        mode: "ingest_only",
        retry_failed: false,
        split_by_shoot: true,
        order: "desc",
        skip_done: true,
      }),
    );

    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "扫描与任务" })).not.toBeInTheDocument();
  });

  it("sends a whole-library cull with retry_failed and lists the live queue", async () => {
    vi.mocked(api.startScan).mockResolvedValue({
      job_id: "fedcba9876543210",
      status: "queued",
      target_dir: null,
      retry_failed: true,
      mode: "cull",
    });
    vi.mocked(api.listJobs).mockResolvedValue([
      job("j1", { status: "running", target_dir: "2025/2025-05-17", stage_current: "ingest", done_count: 1, total_count: 4 }),
      job("j2", { status: "failed", error: "LibRaw: data corrupted", mode: "ingest_only" }),
    ]);
    await renderInStore(
      <>
        <TopBar />
        <JobsDrawer />
      </>,
    );
    fireEvent.click(screen.getByRole("button", { name: /扫描 \/ 任务/ }));
    const drawer = screen.getByRole("dialog", { name: "扫描与任务" });

    const j1 = await within(drawer).findByTestId("job-j1");
    expect(j1).toHaveTextContent("运行中");
    expect(j1).toHaveTextContent("1 / 4");
    expect(within(drawer).getByTestId("job-j2")).toHaveTextContent("失败");
    expect(within(drawer).getByTestId("job-j2")).toHaveTextContent("全库");
    expect(within(drawer).getByText("LibRaw: data corrupted")).toBeInTheDocument();

    act(() =>
      emitJobEvent({
        job_id: "j1",
        status: "running",
        stage: "diagnose",
        done: 3,
        total: 4,
        message: "DSC01003.ARW",
        job_status: "running",
      }),
    );
    expect(j1).toHaveTextContent("3 / 4");
    expect(j1).toHaveTextContent("diagnose");
    expect(j1).toHaveTextContent("DSC01003.ARW");

    // without the date split the request is the plain single-job scan
    fireEvent.click(within(drawer).getByRole("checkbox", { name: /按日期子目录拆分入队/ }));
    fireEvent.click(within(drawer).getByRole("checkbox", { name: /retry_failed/ }));
    fireEvent.click(within(drawer).getByRole("button", { name: /开始扫描入队/ }));
    await waitFor(() =>
      expect(api.startScan).toHaveBeenCalledWith({
        target_dir: null,
        mode: "cull",
        retry_failed: true,
        split_by_shoot: false,
      }),
    );

    fireEvent.click(screen.getByTestId("jobs-backdrop"));
    expect(screen.queryByRole("dialog", { name: "扫描与任务" })).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------

describe("CleanupDrawer", () => {
  const raw1 = `2025/${SHOOT}/DSC01001.ARW`;

  beforeEach(() => {
    setPhotos([
      makePhoto(1, { user_pick: -1 }),
      makePhoto(2, { tier: "reject_hard", deletable: true }),
      makePhoto(3),
    ]);
    vi.mocked(api.enqueueLrRejects).mockResolvedValue({ queued: [], skipped: [] });
    vi.mocked(api.moveToTrash).mockResolvedValue({
      moved: [{ rel_path: raw1, trash_rel_path: `_trash/${raw1}` }],
    });
    vi.mocked(api.restoreFromTrash).mockResolvedValue({ restored: [raw1] });
  });

  async function openCleanup() {
    await renderInStore(
      <>
        <TopBar />
        <CleanupDrawer />
      </>,
    );
    fireEvent.click(screen.getByRole("button", { name: /清理 \/ 同步/ }));
    return screen.getByRole("dialog", { name: "安全双轨清理" });
  }

  it("enqueues rejected photos to the Lightroom queue", async () => {
    vi.mocked(api.listPendingLrRejects).mockResolvedValue([
      { id: 9, photo_id: 7, target_rel_path: "2025/2025-04-01/DSC00007.ARW", action: "reject", queued_at: "2026-12-06T10:00:00Z", synced_at: null },
    ]);
    const drawer = await openCleanup();
    expect(within(drawer).getByText("绝不物理删除原片：仅 Lightroom 标旗或原子移入 _trash")).toBeInTheDocument();
    expect(await within(drawer).findByText("2025/2025-04-01/DSC00007.ARW")).toBeInTheDocument();

    fireEvent.click(within(drawer).getByRole("button", { name: "推送 1 张至 Lightroom 同步队列" }));
    await waitFor(() => expect(api.enqueueLrRejects).toHaveBeenCalledWith([1]));

    fireEvent.click(within(drawer).getByRole("checkbox", { name: /同时包含 AI 建议删除/ }));
    fireEvent.click(within(drawer).getByRole("button", { name: "推送 2 张至 Lightroom 同步队列" }));
    await waitFor(() => expect(api.enqueueLrRejects).toHaveBeenLastCalledWith([1, 2]));
  });

  it("moves rejected originals to _trash after confirmation and restores the entry", async () => {
    const drawer = await openCleanup();
    fireEvent.click(within(drawer).getByRole("tab", { name: /轨 2/ }));
    expect(within(drawer).getByText(/1 张 · 1 个文件 · 40.3 MB/)).toBeInTheDocument();

    fireEvent.click(within(drawer).getByRole("button", { name: /^移入 _trash$/ }));
    expect(api.moveToTrash).not.toHaveBeenCalled();
    fireEvent.click(within(drawer).getByRole("button", { name: "确认移入" }));
    await waitFor(() => expect(api.moveToTrash).toHaveBeenCalledWith({ photo_id: null, rel_paths: [raw1] }));

    const restore = await within(drawer).findByRole("button", { name: /恢复原位/ });
    expect(within(drawer).getByText("已标废 1 张原片")).toBeInTheDocument();
    fireEvent.click(restore);
    await waitFor(() => expect(api.restoreFromTrash).toHaveBeenCalledWith({ photo_id: null, rel_paths: [raw1] }));
    await waitFor(() => expect(within(drawer).queryByRole("button", { name: /恢复原位/ })).not.toBeInTheDocument());
  });
});

// ---------------------------------------------------------------------------

describe("ShortcutsModal and ToastStack", () => {
  it("lists every shortcut and closes on Escape", async () => {
    await renderInStore(
      <>
        <TopBar />
        <ShortcutsModal />
      </>,
    );
    fireEvent.click(screen.getByRole("button", { name: "键盘快捷键" }));
    const modal = screen.getByRole("dialog", { name: "键盘快捷键" });
    for (const group of ["浏览与视图", "标记与筛选", "光学检视"]) {
      expect(within(modal).getByText(group)).toBeInTheDocument();
    }
    for (const key of ["←/→", "G", "L/Enter", "C", "Tab", "/", "?", "P", "X", "U", "0–5", "A", "N", "Z", "E", "K"]) {
      expect(within(modal).getByText(key, { selector: "kbd" })).toBeInTheDocument();
    }
    expect(within(modal).getByText("1:1 放大")).toBeInTheDocument();
    expect(within(modal).getByText("峰值对焦")).toBeInTheDocument();
    expect(within(modal).getByText("切换场景类别")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "键盘快捷键" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "键盘快捷键" }));
    fireEvent.click(screen.getByTestId("shortcuts-backdrop"));
    expect(screen.queryByRole("dialog", { name: "键盘快捷键" })).not.toBeInTheDocument();
  });

  it("undoes a trash move from its toast", async () => {
    const jpg = `2025/${SHOOT}/DSC01001.JPG`;
    const photo = makePhoto(1, {
      files: [file(`2025/${SHOOT}/DSC01001.ARW`), file(jpg)],
      companion_non_raw: [jpg],
      has_companion_non_raw: true,
    });
    setPhotos([photo]);
    vi.mocked(api.moveToTrash).mockResolvedValue({
      moved: [{ rel_path: jpg, trash_rel_path: `_trash/${jpg}` }],
      photo: { ...photo, companion_non_raw: [], has_companion_non_raw: false },
    });
    vi.mocked(api.restoreFromTrash).mockResolvedValue({ restored: [jpg] });

    await renderInStore(
      <>
        <InspectorPanel />
        <ToastStack />
      </>,
      1,
    );
    fireEvent.click(screen.getByRole("button", { name: /移出伴生非RAW至 _trash/ }));
    const toast = (await screen.findByText(/已移入回收站/)).closest("[role=status]") as HTMLElement;
    expect(toast).toHaveTextContent("1 个文件");

    fireEvent.click(within(toast).getByRole("button", { name: "撤销" }));
    await waitFor(() => expect(api.restoreFromTrash).toHaveBeenCalledWith({ photo_id: 1, rel_paths: [jpg] }));
    expect(screen.queryByText(/已移入回收站/)).not.toBeInTheDocument();
    expect(await screen.findByText(/已从回收站恢复/)).toBeInTheDocument();
  });

  it("dismisses a toast", async () => {
    function Pusher() {
      const { pushToast } = useDarkroom();
      return <button onClick={() => pushToast({ kind: "error", text: "提交扫描失败", durationMs: 0 })}>push</button>;
    }
    await renderInStore(
      <>
        <Pusher />
        <ToastStack />
      </>,
    );
    fireEvent.click(screen.getByText("push"));
    const toast = screen.getByRole("alert");
    expect(toast).toHaveTextContent("提交扫描失败");
    expect(toast.querySelector(".bg-reject-hard")).not.toBeNull();
    fireEvent.click(within(toast).getByRole("button", { name: "关闭通知" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
