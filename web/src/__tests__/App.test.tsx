import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../App";
import * as api from "../api/client";
import type { MarkRequest, PhotoView } from "../api/types";

// Every network call of the store is a mock; the pure URL builders stay real.
vi.mock("../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api/client")>();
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
    moveToTrash: vi.fn(),
    restoreFromTrash: vi.fn(),
    enqueueLrRejects: vi.fn(),
    prefetchPhotoNeighbors: vi.fn(),
  };
});

// jsdom has no 2D canvas: the overlay renderer is observed, not run.
vi.mock("../lib/focusPeaking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/focusPeaking")>();
  return { ...actual, renderPeakingOverlay: vi.fn(() => true), clearPeakingOverlay: vi.fn() };
});

const SHOOT = "2025-05-17";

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
    files: [],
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

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(api.listShoots).mockResolvedValue([
    { shoot: SHOOT, photo_count: 3, preview_count: 3, first_capture_epoch: null, last_capture_epoch: null },
  ]);
  vi.mocked(api.listPhotos).mockResolvedValue({
    items: [
      makePhoto(1, { tier: "reject_hard", deletable: true, reasons: ["misfocus_subject"] }),
      makePhoto(2, { tier: "review_suspect", reasons: ["eyes_suspect"] }),
      makePhoto(3),
    ],
    limit: 400,
    offset: 0,
    next_offset: null,
  });
  vi.mocked(api.getShootOptions).mockImplementation(async (shoot) => ({ shoot, ignore_eyes: false, options: {} }));
  vi.mocked(api.listJobs).mockResolvedValue([]);
  vi.mocked(api.listPendingLrRejects).mockResolvedValue([]);
  vi.mocked(api.subscribeJobEvents).mockReturnValue(() => {});
  vi.mocked(api.markPhoto).mockImplementation(async (photoId: number, body: MarkRequest) => ({
    photo_id: photoId,
    user_pick: body.user_pick ?? 0,
    user_stars: body.user_stars ? body.user_stars : null,
    accepted_suggestion: body.accepted_suggestion ?? false,
    updated_at: null,
  }));
  vi.mocked(api.setSceneCategory).mockResolvedValue({
    shoot: SHOOT,
    scene_id: "s1",
    category: "documentary",
    photos: 3,
    counts: { photos: 3, deletable: 1 },
    recull_ms: 8,
  });
});

async function renderApp() {
  render(<App />);
  await screen.findByTestId("grid-photo-3");
  await waitFor(() => expect(screen.getByTestId("grid-photo-1")).toHaveAttribute("aria-selected", "true"));
}

/** A key pressed on the page itself, not inside a control. */
function press(key: string, init: Partial<KeyboardEventInit> = {}) {
  fireEvent.keyDown(document.body, { key, ...init });
}

function stage(): HTMLElement {
  return screen.getByRole("main");
}

// ---------------------------------------------------------------------------

describe("App shell", () => {
  it("renders the top bar, shoot rail, grid and inspector with the loaded shoot", async () => {
    await renderApp();
    expect(screen.getByText("RAWSELECT")).toBeInTheDocument();
    expect(screen.getByRole("searchbox", { name: "语义搜索" })).toBeInTheDocument();
    expect(screen.getByRole("complementary", { name: "拍摄场次" })).toBeInTheDocument();
    expect(screen.getByTestId(`shoot-${SHOOT}`)).toHaveAttribute("aria-current", "true");
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();
    expect(screen.getByRole("complementary", { name: "光学检视" })).toBeInTheDocument();
    expect(screen.getByTestId("inspector-focus-crop")).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});

describe("darkroom hotkeys", () => {
  it("switches views and the loupe tools from the keyboard", async () => {
    await renderApp();

    press("l");
    expect(within(stage()).getByTestId("loupe-hud")).toBeInTheDocument();
    expect(screen.queryByTestId("virtual-grid")).not.toBeInTheDocument();
    const loupeImg = () => within(stage()).getByRole("img", { name: "DSC01001" });
    expect(loupeImg().getAttribute("src")).toContain("/photos/1/preview");

    press("z");
    expect(loupeImg().getAttribute("src")).toContain("/photos/1/focus-crop");
    press("Z");
    expect(loupeImg().getAttribute("src")).toContain("/photos/1/preview");

    const peaking = within(stage()).getByRole("button", { name: /峰值对焦/ });
    expect(peaking).toHaveAttribute("aria-pressed", "false");
    press("e");
    expect(peaking).toHaveAttribute("aria-pressed", "true");
    press("e");
    expect(peaking).toHaveAttribute("aria-pressed", "false");

    press("c");
    expect(within(stage()).getByTestId("compare-grid")).toBeInTheDocument();
    expect(screen.queryByTestId("loupe-hud")).not.toBeInTheDocument();

    press("g");
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();
    expect(screen.queryByTestId("compare-grid")).not.toBeInTheDocument();
  });

  it("opens the loupe from the grid with Enter and at 1:1 with Z; Escape backs out a layer at a time", async () => {
    await renderApp();

    press("Enter");
    expect(within(stage()).getByTestId("loupe-hud")).toBeInTheDocument();
    press("Escape");
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();

    press("z");
    expect(within(stage()).getByRole("img", { name: "DSC01001" }).getAttribute("src")).toContain("/focus-crop");
    press("Escape");
    expect(within(stage()).getByRole("img", { name: "DSC01001" }).getAttribute("src")).toContain("/preview");
    press("Escape");
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();
  });

  it("marks, rates, accepts, recategorises and steps through photos", async () => {
    await renderApp();

    press("p");
    await waitFor(() => expect(api.markPhoto).toHaveBeenLastCalledWith(1, { user_pick: 1 }));
    press("X");
    await waitFor(() => expect(api.markPhoto).toHaveBeenLastCalledWith(1, { user_pick: -1 }));
    press("u");
    await waitFor(() => expect(api.markPhoto).toHaveBeenLastCalledWith(1, { user_pick: 0 }));
    press("4");
    await waitFor(() => expect(api.markPhoto).toHaveBeenLastCalledWith(1, { user_stars: 4 }));
    // photo 1 is a suggested delete: accepting it rejects
    press("a");
    await waitFor(() =>
      expect(api.markPhoto).toHaveBeenLastCalledWith(1, { user_pick: -1, accepted_suggestion: true }),
    );
    press("k");
    await waitFor(() => expect(api.setSceneCategory).toHaveBeenCalledWith(SHOOT, "s1", "documentary"));

    press("ArrowRight");
    expect(screen.getByTestId("grid-photo-2")).toHaveAttribute("aria-selected", "true");
    press("p");
    await waitFor(() => expect(api.markPhoto).toHaveBeenLastCalledWith(2, { user_pick: 1 }));
    press("ArrowLeft");
    expect(screen.getByTestId("grid-photo-1")).toHaveAttribute("aria-selected", "true");
    expect(api.markPhoto).toHaveBeenCalledTimes(6);
  });

  it("clears user_stars back to model_stars on pressing 0 and sends accepted_suggestion on A", async () => {
    await renderApp();

    const tile1 = () => screen.getByTestId("grid-photo-1");
    expect(within(tile1()).getByTitle("模型星级")).toHaveTextContent("3★");

    press("4");
    await waitFor(() => expect(api.markPhoto).toHaveBeenLastCalledWith(1, { user_stars: 4 }));
    expect(within(tile1()).getByTitle("我的星级")).toHaveTextContent("4★");

    press("0");
    await waitFor(() => expect(api.markPhoto).toHaveBeenLastCalledWith(1, { user_stars: 0 }));
    expect(within(tile1()).getByTitle("模型星级")).toHaveTextContent("3★");

    // photo 1 is deletable -> A sends reject + accepted_suggestion
    press("a");
    await waitFor(() =>
      expect(api.markPhoto).toHaveBeenLastCalledWith(1, { user_pick: -1, accepted_suggestion: true }),
    );

    // photo 3 is keep (not deletable) -> A sends keep + accepted_suggestion
    press("ArrowRight");
    press("ArrowRight");
    expect(screen.getByTestId("grid-photo-3")).toHaveAttribute("aria-selected", "true");
    press("a");
    await waitFor(() =>
      expect(api.markPhoto).toHaveBeenLastCalledWith(3, { user_pick: 1, accepted_suggestion: true }),
    );
  });

  it("toggles zen mode with Tab, hiding and restoring both rails", async () => {
    await renderApp();

    press("Tab");
    expect(screen.queryByRole("complementary", { name: "拍摄场次" })).not.toBeInTheDocument();
    expect(screen.queryByRole("complementary", { name: "光学检视" })).not.toBeInTheDocument();
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();

    press("Tab");
    expect(screen.getByRole("complementary", { name: "拍摄场次" })).toBeInTheDocument();
    expect(screen.getByRole("complementary", { name: "光学检视" })).toBeInTheDocument();
  });

  it("focuses search with / and never marks while typing in it", async () => {
    await renderApp();
    const input = screen.getByRole("searchbox", { name: "语义搜索" });

    press("/");
    expect(input).toHaveFocus();

    for (const key of ["p", "x", "4", "g", "l", "c", "Tab"]) fireEvent.keyDown(input, { key });
    expect(api.markPhoto).not.toHaveBeenCalled();
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();
    expect(screen.getByRole("complementary", { name: "拍摄场次" })).toBeInTheDocument();

    fireEvent.keyDown(input, { key: "Escape" });
    expect(input).not.toHaveFocus();
    press("p");
    await waitFor(() => expect(api.markPhoto).toHaveBeenCalledWith(1, { user_pick: 1 }));
  });

  it("leaves browser shortcuts with Ctrl / Cmd / Alt alone", async () => {
    await renderApp();
    press("p", { ctrlKey: true });
    press("x", { metaKey: true });
    press("l", { altKey: true });
    expect(api.markPhoto).not.toHaveBeenCalled();
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();
  });

  it("opens the shortcuts modal with ?, ignores stage keys under it and closes it on Escape", async () => {
    await renderApp();

    press("?");
    const modal = screen.getByRole("dialog", { name: "键盘快捷键" });
    expect(within(modal).getByText("P", { selector: "kbd" })).toBeInTheDocument();

    press("p");
    press("l");
    expect(api.markPhoto).not.toHaveBeenCalled();
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();

    press("Escape");
    expect(screen.queryByRole("dialog", { name: "键盘快捷键" })).not.toBeInTheDocument();
    // Escape closed only the modal, the stage stays put
    expect(within(stage()).getByTestId("virtual-grid")).toBeInTheDocument();

    press("?");
    expect(screen.getByRole("dialog", { name: "键盘快捷键" })).toBeInTheDocument();
    press("?");
    expect(screen.queryByRole("dialog", { name: "键盘快捷键" })).not.toBeInTheDocument();
  });
});
