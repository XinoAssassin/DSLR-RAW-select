import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useEffect, type ReactElement } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "../../api/client";
import type { MarkRequest, PhotoView } from "../../api/types";
import { renderPeakingOverlay, type PeakingConfig } from "../../lib/focusPeaking";
import { DarkroomProvider, useDarkroom } from "../../state/useDarkroomStore";
import { CompareView } from "../CompareView";
import { Filmstrip } from "../Filmstrip";
import { InspectorPanel } from "../InspectorPanel";
import { LoupeView } from "../LoupeView";
import { PeakingImage } from "../PeakingImage";
import { VirtualGrid } from "../VirtualGrid";

// Every network call of the store is a mock; the pure URL builders stay real.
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
    markPhoto: vi.fn(),
    searchPhotos: vi.fn(),
    prefetchPhotoNeighbors: vi.fn(),
  };
});

// jsdom has no 2D canvas: the overlay renderer is observed, not run.
vi.mock("../../lib/focusPeaking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../lib/focusPeaking")>();
  return { ...actual, renderPeakingOverlay: vi.fn(() => true), clearPeakingOverlay: vi.fn() };
});

const PEAKING_OFF: PeakingConfig = { enabled: false, color: "red", sensitivity: 55, opacity: 0.92 };

function makePhoto(id: number, over: Partial<PhotoView> = {}): PhotoView {
  const stem = `DSC0${1000 + id}`;
  return {
    id,
    shoot: "2025-05-17",
    rel_dir: "2025/2025-05-17",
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
    files: [],
    pixel_rel_path: `2025/2025-05-17/${stem}.ARW`,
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

function setPhotos(photos: PhotoView[]) {
  vi.mocked(api.listPhotos).mockResolvedValue({
    items: photos,
    limit: 400,
    offset: 0,
    next_offset: null,
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(api.listShoots).mockResolvedValue([
    {
      shoot: "2025-05-17",
      photo_count: 5,
      preview_count: 5,
      first_capture_epoch: null,
      last_capture_epoch: null,
    },
  ]);
  vi.mocked(api.getShootOptions).mockResolvedValue({ shoot: "2025-05-17", ignore_eyes: false, options: {} });
  vi.mocked(api.listJobs).mockResolvedValue([]);
  vi.mocked(api.listPendingLrRejects).mockResolvedValue([]);
  vi.mocked(api.subscribeJobEvents).mockReturnValue(() => {});
  vi.mocked(api.markPhoto).mockImplementation(async (photoId: number, body: MarkRequest) => ({
    photo_id: photoId,
    user_pick: body.user_pick ?? 0,
    user_stars: body.user_stars ?? null,
    accepted_suggestion: false,
    updated_at: null,
  }));
});

/** Shows the store fields the views are expected to drive. */
function Probe() {
  const { viewMode, activePhotoId, compareCount, loupeZoom1to1, photos } = useDarkroom();
  return (
    <div
      data-testid="probe"
      data-view-mode={viewMode}
      data-active={activePhotoId ?? ""}
      data-compare-count={compareCount}
      data-zoom={String(loupeZoom1to1)}
      data-loaded={photos.length}
    />
  );
}

async function renderInStore(ui: ReactElement, expectedPhotos: number) {
  render(
    <DarkroomProvider>
      <Probe />
      {ui}
    </DarkroomProvider>,
  );
  await waitFor(() => expect(probe().dataset.loaded).toBe(String(expectedPhotos)));
}

function probe(): HTMLElement {
  return screen.getByTestId("probe");
}

// ---------------------------------------------------------------------------

describe("PeakingImage", () => {
  it("keeps the photo a native <img> with the given src under a transparent canvas", () => {
    render(<PeakingImage src="/api/v1/photos/7/preview?k=abc" alt="DSC07" peaking={PEAKING_OFF} />);
    const img = screen.getByRole("img", { name: "DSC07" });
    expect(img.tagName).toBe("IMG");
    expect(img).toHaveAttribute("src", "/api/v1/photos/7/preview?k=abc");
    const canvas = screen.getByTestId("peaking-canvas");
    expect(canvas.parentElement).toBe(img.parentElement);
    expect(canvas).toHaveClass("pointer-events-none", "absolute", "inset-0");
    expect(screen.queryByTestId("focus-reticle")).not.toBeInTheDocument();
  });

  it("draws the focus-crop reticle as percentages of the image", () => {
    render(
      <PeakingImage
        src="/p.jpg"
        alt="p"
        peaking={PEAKING_OFF}
        showFocusReticle
        focusCropBox={{ cx: 500, cy: 250, w: 200, h: 100, src_w: 1000, src_h: 500 }}
      />,
    );
    const reticle = screen.getByTestId("focus-reticle");
    expect(reticle).toHaveStyle({ left: "40%", top: "40%", width: "20%", height: "20%" });
    expect(reticle).toHaveClass("border-dashed");
  });

  it("clamps a reticle that runs past the edge and skips a box without a source size", () => {
    const { rerender } = render(
      <PeakingImage
        src="/p.jpg"
        alt="p"
        peaking={PEAKING_OFF}
        showFocusReticle
        focusCropBox={{ cx: 950, cy: 20, w: 200, h: 100, src_w: 1000, src_h: 500 }}
      />,
    );
    expect(screen.getByTestId("focus-reticle")).toHaveStyle({ left: "85%", top: "0%", width: "15%" });

    rerender(
      <PeakingImage
        src="/p.jpg"
        alt="p"
        peaking={PEAKING_OFF}
        showFocusReticle
        focusCropBox={{ cx: 10, cy: 10, w: 5, h: 5, src_w: 0, src_h: 0 }}
      />,
    );
    expect(screen.queryByTestId("focus-reticle")).not.toBeInTheDocument();
  });

  it("renders the fallback when src is null or the image fails", () => {
    const { rerender } = render(<PeakingImage src={null} alt="none" peaking={PEAKING_OFF} />);
    expect(screen.getByText("预览未缓存")).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();

    rerender(<PeakingImage src={null} alt="none" peaking={PEAKING_OFF} emptyLabel="暂无切片" />);
    expect(screen.getByText("暂无切片")).toBeInTheDocument();

    rerender(<PeakingImage src="/broken.jpg" alt="broken" peaking={PEAKING_OFF} />);
    fireEvent.error(screen.getByRole("img", { name: "broken" }));
    expect(screen.getByText("预览未缓存")).toBeInTheDocument();
  });

  it("renders the peaking overlay once the image is loaded and peaking is on", () => {
    const on: PeakingConfig = { ...PEAKING_OFF, enabled: true, color: "cyan", sensitivity: 70 };
    render(<PeakingImage src="/p.jpg" alt="p" peaking={on} />);
    expect(renderPeakingOverlay).not.toHaveBeenCalled();

    const img = screen.getByRole("img", { name: "p" });
    fireEvent.load(img);
    expect(renderPeakingOverlay).toHaveBeenCalledWith(img, screen.getByTestId("peaking-canvas"), {
      color: "cyan",
      sensitivity: 70,
      opacity: 0.92,
    });
  });
});

// ---------------------------------------------------------------------------

describe("VirtualGrid", () => {
  const photos = [
    makePhoto(1, { tier: "reject_hard", deletable: true, reasons: ["misfocus_subject"] }),
    makePhoto(2, { tier: "reject_hard", deletable: true, reasons: ["motion_blur"] }),
    makePhoto(3),
  ];

  beforeEach(() => setPhotos(photos));

  it("renders tiles with Chinese reason labels and the thumbnail URL", async () => {
    await renderInStore(<VirtualGrid />, 3);
    expect(within(screen.getByTestId("grid-photo-1")).getByText("主体失焦")).toBeInTheDocument();
    expect(within(screen.getByTestId("grid-photo-2")).getByText("快门手抖糊")).toBeInTheDocument();

    const tile3 = screen.getByTestId("grid-photo-3");
    expect(within(tile3).getByText("DSC01003")).toBeInTheDocument();
    expect(within(tile3).getByText("1/250s · f/2.8")).toBeInTheDocument();
    const thumb = within(tile3).getByRole("img", { name: "DSC01003" });
    expect(thumb.getAttribute("src")).toMatch(/^\/api\/v1\/photos\/3\/thumb\?k=/);
    expect(thumb).toHaveClass("object-contain");
  });

  it("selects on click and opens the loupe on double-click", async () => {
    await renderInStore(<VirtualGrid />, 3);
    await waitFor(() => expect(probe().dataset.active).toBe("1"));

    fireEvent.click(screen.getByTestId("grid-photo-2"));
    expect(probe().dataset.active).toBe("2");
    expect(screen.getByTestId("grid-photo-2")).toHaveAttribute("aria-selected", "true");
    expect(probe().dataset.viewMode).toBe("grid");

    fireEvent.doubleClick(screen.getByTestId("grid-photo-3"));
    expect(probe().dataset.active).toBe("3");
    expect(probe().dataset.viewMode).toBe("loupe");
  });

  it("marks from the quick action buttons without changing the selection", async () => {
    await renderInStore(<VirtualGrid />, 3);
    await waitFor(() => expect(probe().dataset.active).toBe("1"));

    fireEvent.click(within(screen.getByTestId("grid-photo-3")).getByRole("button", { name: /保留/ }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(3, { user_pick: 1 }));

    fireEvent.click(within(screen.getByTestId("grid-photo-2")).getByRole("button", { name: /标废/ }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(2, { user_pick: -1 }));

    expect(probe().dataset.active).toBe("1");
    expect(probe().dataset.viewMode).toBe("grid");

    fireEvent.click(within(screen.getByTestId("grid-photo-2")).getByRole("button", { name: /对比/ }));
    expect(probe().dataset.active).toBe("2");
    expect(probe().dataset.viewMode).toBe("compare");
  });

  it("shows an empty state when the shoot has no photos", async () => {
    setPhotos([]);
    await renderInStore(<VirtualGrid />, 0);
    expect(await screen.findByText("这个场次还没有照片")).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------

describe("LoupeView", () => {
  const photos = [
    makePhoto(1, { quality_pct: 0.734, reasons: ["eyes_suspect"], tier: "review_suspect" }),
    makePhoto(2),
    makePhoto(3, { focus_crop_key: null, focus_crop_box: null }),
  ];

  beforeEach(() => setPhotos(photos));

  it("renders the EXIF HUD and the ICC preview", async () => {
    await renderInStore(<LoupeView />, 3);
    const hud = await screen.findByTestId("loupe-hud");
    expect(hud).toHaveTextContent("1 / 3");
    expect(hud).toHaveTextContent("DSC01001");
    expect(hud).toHaveTextContent("1/250s · f/2.8 · ISO 400 · 85mm · 73%");
    expect(within(hud).getByText("疑似闭眼")).toBeInTheDocument();

    const img = screen.getByRole("img", { name: "DSC01001" });
    expect(img.getAttribute("src")).toMatch(/^\/api\/v1\/photos\/1\/preview\?k=/);
    expect(screen.getByText("Adobe RGB")).toBeInTheDocument();
    expect(screen.getByTestId("focus-reticle")).toBeInTheDocument();
  });

  it("switches to the 1:1 focus crop URL and back", async () => {
    await renderInStore(<LoupeView />, 3);
    const zoom = await screen.findByRole("button", { name: /1:1 放大/ });

    fireEvent.click(zoom);
    expect(probe().dataset.zoom).toBe("true");
    expect(screen.getByRole("img", { name: "DSC01001" }).getAttribute("src")).toMatch(
      /^\/api\/v1\/photos\/1\/focus-crop\?k=/,
    );
    expect(screen.getByText("1:1 对焦切片 · 768px · 人脸眼部")).toBeInTheDocument();
    expect(screen.queryByTestId("focus-reticle")).not.toBeInTheDocument();

    fireEvent.click(zoom);
    expect(screen.getByRole("img", { name: "DSC01001" }).getAttribute("src")).toContain("/photos/1/preview");
  });

  it("keeps the preview and says so when a photo has no focus crop", async () => {
    await renderInStore(<LoupeView />, 3);
    fireEvent.click(await screen.findByTestId("filmstrip-thumb-3"));
    fireEvent.click(screen.getByRole("button", { name: /1:1 放大/ }));

    expect(screen.getByText(/当前照片暂无 1:1 焦点切片（可能为仅归档模式）/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "DSC01003" }).getAttribute("src")).toContain("/photos/3/preview");

    fireEvent.click(screen.getByRole("button", { name: "返回完整预览" }));
    expect(probe().dataset.zoom).toBe("false");
  });

  it("toggles the focus peaking controls", async () => {
    await renderInStore(<LoupeView />, 3);
    const toggle = await screen.findByRole("button", { name: /峰值对焦/ });
    expect(toggle).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByLabelText("峰值灵敏度")).not.toBeInTheDocument();

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    const slider = screen.getByLabelText("峰值灵敏度") as HTMLInputElement;
    expect(slider.value).toBe("55");

    fireEvent.change(slider, { target: { value: "80" } });
    expect(slider.value).toBe("80");

    const cyan = screen.getByRole("button", { name: "峰值颜色：青" });
    fireEvent.click(cyan);
    expect(cyan).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "峰值颜色：红" })).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(toggle);
    expect(screen.queryByLabelText("峰值灵敏度")).not.toBeInTheDocument();
  });

  it("dispatches markPhoto for 保留 / 标废 and steps with the chevrons", async () => {
    await renderInStore(<LoupeView />, 3);
    const hud = await screen.findByTestId("loupe-hud");

    fireEvent.click(within(hud).getByRole("button", { name: /保留/ }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(1, { user_pick: 1 }));
    await waitFor(() =>
      expect(within(hud).getByRole("button", { name: /保留/ })).toHaveAttribute("aria-pressed", "true"),
    );

    fireEvent.click(within(hud).getByRole("button", { name: /标废/ }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(1, { user_pick: -1 }));

    fireEvent.click(screen.getByRole("button", { name: "下一张" }));
    expect(probe().dataset.active).toBe("2");
    expect(hud).toHaveTextContent("2 / 3");

    fireEvent.click(within(hud).getByRole("button", { name: /并排对比/ }));
    expect(probe().dataset.viewMode).toBe("compare");
  });
});

// ---------------------------------------------------------------------------

describe("CompareView", () => {
  const photos = [
    makePhoto(1, { group_id: "g1", quality_pct: 0.4, reasons: ["worse_in_group"], tier: "reject_dup" }),
    makePhoto(2, { group_id: "g1", quality_pct: 0.9 }),
    makePhoto(3, { group_id: "g1", quality_pct: 0.6 }),
    makePhoto(4, { group_id: "g1", quality_pct: 0.2 }),
    makePhoto(5, { scene_id: "s2" }),
  ];

  beforeEach(() => setPhotos(photos));

  it("renders 2-up then 4-up slots for burst siblings", async () => {
    await renderInStore(<CompareView />, 5);
    expect(await screen.findByTestId("compare-slot-1")).toBeInTheDocument();
    expect(screen.getByTestId("compare-slot-2")).toBeInTheDocument();
    expect(screen.queryByTestId("compare-slot-3")).not.toBeInTheDocument();
    expect(screen.getByText("连拍组对比")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "4 联" }));
    expect(probe().dataset.compareCount).toBe("4");
    for (const id of [1, 2, 3, 4]) expect(screen.getByTestId(`compare-slot-${id}`)).toBeInTheDocument();
    expect(screen.queryByTestId("compare-slot-5")).not.toBeInTheDocument();
    expect(screen.getByTestId("compare-grid")).toHaveClass("grid-cols-2", "grid-rows-2");

    // the top-scoring frame is flagged; the flagged-worse frame shows its reason instead
    expect(within(screen.getByTestId("compare-slot-2")).getByText("同组最高分")).toBeInTheDocument();
    expect(within(screen.getByTestId("compare-slot-1")).getByText("同组次优")).toBeInTheDocument();
    expect(screen.getAllByText("同组最高分")).toHaveLength(1);
  });

  it("shows the preview beside the 1:1 focus crop in synced mode, and each alone in the others", async () => {
    await renderInStore(<CompareView />, 5);
    const srcs = () =>
      within(screen.getByTestId("compare-slot-1"))
        .getAllByRole("img")
        .map((img) => img.getAttribute("src") ?? "");

    await screen.findByTestId("compare-slot-1");
    expect(screen.getByRole("button", { name: "同步 1:1 眼部切片" })).toHaveAttribute("aria-pressed", "true");
    expect(srcs()).toHaveLength(2);
    expect(srcs().some((s) => s.includes("/photos/1/preview"))).toBe(true);
    expect(srcs().some((s) => s.includes("/photos/1/focus-crop"))).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "仅看 1:1 切片" }));
    expect(srcs()).toHaveLength(1);
    expect(srcs()[0]).toContain("/photos/1/focus-crop");

    fireEvent.click(screen.getByRole("button", { name: "仅看 1:1 切片" }));
    fireEvent.click(screen.getByRole("button", { name: "同步 1:1 眼部切片" }));
    expect(srcs()).toHaveLength(1);
    expect(srcs()[0]).toContain("/photos/1/preview");
  });

  it("marks individual slots directly and opens one in the loupe", async () => {
    await renderInStore(<CompareView />, 5);
    const slot2 = await screen.findByTestId("compare-slot-2");

    fireEvent.click(within(slot2).getByRole("button", { name: "标废" }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(2, { user_pick: -1 }));
    fireEvent.click(within(screen.getByTestId("compare-slot-1")).getByRole("button", { name: "保留" }));
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(1, { user_pick: 1 }));
    // marking is not selecting
    expect(probe().dataset.active).toBe("1");

    fireEvent.click(within(screen.getByTestId("compare-slot-2")).getByRole("button", { name: "灯箱" }));
    expect(probe().dataset.active).toBe("2");
    expect(probe().dataset.viewMode).toBe("loupe");
  });

  it("focuses a slot on click", async () => {
    await renderInStore(<CompareView />, 5);
    fireEvent.click(await screen.findByTestId("compare-slot-2"));
    expect(probe().dataset.active).toBe("2");
    expect(screen.getByTestId("compare-slot-2")).toHaveClass("border-active-ring");
  });
});

// ---------------------------------------------------------------------------

describe("Filmstrip", () => {
  const photos = [makePhoto(1), makePhoto(2, { user_pick: 1 }), makePhoto(3, { tier: "reject_hard" })];

  beforeEach(() => setPhotos(photos));

  it("renders thumbnails and selects the clicked frame", async () => {
    await renderInStore(<Filmstrip />, 3);
    const first = await screen.findByTestId("filmstrip-thumb-1");
    await waitFor(() => expect(first).toHaveAttribute("aria-current", "true"));
    expect(first.querySelector("img")?.getAttribute("src")).toMatch(/^\/api\/v1\/photos\/1\/thumb\?k=/);
    expect(screen.getByTestId("filmstrip-thumb-2").querySelector(".bg-pick")).not.toBeNull();
    expect(screen.getByTestId("filmstrip-thumb-3").querySelector(".bg-reject-hard")).not.toBeNull();

    const third = screen.getByTestId("filmstrip-thumb-3");
    fireEvent.click(third);
    expect(probe().dataset.active).toBe("3");
    expect(third).toHaveAttribute("aria-current", "true");
    expect(third).toHaveClass("border-active-ring");
    expect(first).not.toHaveAttribute("aria-current");
  });
});

// ---------------------------------------------------------------------------

function PeakingInspectorHarness() {
  const { peaking, togglePeaking } = useDarkroom();
  useEffect(() => {
    if (!peaking.enabled) togglePeaking();
  }, [peaking.enabled, togglePeaking]);
  if (!peaking.enabled) return null;
  return (
    <>
      <InspectorPanel />
      <Filmstrip />
    </>
  );
}

describe("InspectorPanel", () => {
  const photos = [makePhoto(1), makePhoto(2)];

  beforeEach(() => setPhotos(photos));

  it("renders focus peaking immediately for synchronously cached focus-crop images and across photo switches", async () => {
    const completeSpy = vi.spyOn(HTMLImageElement.prototype, "complete", "get").mockReturnValue(true);
    const widthSpy = vi.spyOn(HTMLImageElement.prototype, "naturalWidth", "get").mockReturnValue(768);
    try {
      await renderInStore(<PeakingInspectorHarness />, 2);

      const cropBtn = await screen.findByTestId("inspector-focus-crop");
      const img1 = within(cropBtn).getByRole("img", { name: "DSC01001 焦点切片" });
      expect(img1.getAttribute("src")).toMatch(/^\/api\/v1\/photos\/1\/focus-crop\?k=/);
      expect(renderPeakingOverlay).toHaveBeenCalledWith(img1, screen.getByTestId("inspector-peaking-canvas"), {
        color: "red",
        sensitivity: 55,
        opacity: 0.92,
      });

      vi.mocked(renderPeakingOverlay).mockClear();
      fireEvent.click(screen.getByTestId("filmstrip-thumb-2"));
      await waitFor(() => expect(probe().dataset.active).toBe("2"));

      const img2 = within(screen.getByTestId("inspector-focus-crop")).getByRole("img", {
        name: "DSC01002 焦点切片",
      });
      expect(img2.getAttribute("src")).toMatch(/^\/api\/v1\/photos\/2\/focus-crop\?k=/);
      expect(renderPeakingOverlay).toHaveBeenCalledWith(img2, screen.getByTestId("inspector-peaking-canvas"), {
        color: "red",
        sensitivity: 55,
        opacity: 0.92,
      });
    } finally {
      completeSpy.mockRestore();
      widthSpy.mockRestore();
    }
  });
});
