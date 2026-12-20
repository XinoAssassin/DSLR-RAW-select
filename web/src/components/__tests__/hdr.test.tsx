import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../../App";
import * as api from "../../api/client";
import {
  DEFAULT_HDR_RECIPE,
  type HdrPreviewResult,
  type HdrRecipe,
  type HdrRecipeResponse,
  type PhotoView,
} from "../../api/types";
import { formatHdrValue, HDR_PREVIEW_DEBOUNCE_MS, hdrRecipesEqual } from "../HdrStudioPanel";
import { SHORTCUT_GROUPS } from "../ShortcutsModal";

// Every network call is a mock; the pure URL builders stay real.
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
    getHdrRecipe: vi.fn(),
    saveHdrRecipe: vi.fn(),
    deleteHdrRecipe: vi.fn(),
    renderHdrPreview: vi.fn(),
    startHdrExportJob: vi.fn(),
  };
});

// jsdom has no 2D canvas: the overlay renderer is observed, not run.
vi.mock("../../lib/focusPeaking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../lib/focusPeaking")>();
  return { ...actual, renderPeakingOverlay: vi.fn(() => true), clearPeakingOverlay: vi.fn() };
});

const SHOOT = "2025-05-17";

const PRESETS: Record<string, HdrRecipe> = {
  natural: {
    ...DEFAULT_HDR_RECIPE,
    hdr_headroom_ev: 1.6,
    highlights: -0.15,
    shadows: 0.1,
    contrast: 0.05,
    saturation: 0.05,
    preset: "natural",
  },
  vivid_daylight: {
    ...DEFAULT_HDR_RECIPE,
    hdr_headroom_ev: 2.4,
    highlights: -0.2,
    shadows: 0.2,
    contrast: 0.1,
    saturation: 0.12,
    preset: "vivid_daylight",
  },
  night_neon: {
    ...DEFAULT_HDR_RECIPE,
    hdr_headroom_ev: 3,
    highlights: -0.1,
    shadows: 0.15,
    contrast: 0.12,
    saturation: 0.1,
    preset: "night_neon",
  },
};

function makePhoto(id: number): PhotoView {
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
  };
}

function recipeResponse(photoId: number, over: Partial<HdrRecipeResponse> = {}): HdrRecipeResponse {
  return {
    photo_id: photoId,
    saved: false,
    recipe: { ...DEFAULT_HDR_RECIPE },
    presets: PRESETS,
    updated_at: null,
    last_exported_at: null,
    last_export_relpath: null,
    export_dir_configured: false,
    ...over,
  };
}

function previewResult(over: Partial<HdrPreviewResult["meta"]> = {}): HdrPreviewResult {
  return {
    blob: new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], { type: "image/jpeg" }),
    meta: { headroomMax: 1.842, peakLinear: 3.21, baseGain: 2.45, ...over },
  };
}

/** A promise the test settles by hand. */
function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

// -- browser APIs jsdom lacks --------------------------------------------------------------

let objectUrlSeq = 0;
const createObjectURL = vi.fn((_blob: Blob) => `blob:hdr-${(objectUrlSeq += 1)}`);
const revokeObjectURL = vi.fn((_url: string) => {});

type MqlListener = (e: MediaQueryListEvent) => void;

/** A (dynamic-range: high) media query the test can flip. */
function stubMatchMedia(initial: boolean) {
  let matches = initial;
  const listeners = new Set<MqlListener>();
  const matchMedia = vi.fn((query: string) => ({
    get matches() {
      return matches;
    },
    media: query,
    addEventListener: (_type: string, fn: MqlListener) => listeners.add(fn),
    removeEventListener: (_type: string, fn: MqlListener) => listeners.delete(fn),
  }));
  vi.stubGlobal("matchMedia", matchMedia);
  return {
    matchMedia,
    listeners,
    set(next: boolean) {
      matches = next;
      for (const fn of [...listeners]) fn({ matches: next } as MediaQueryListEvent);
    },
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  objectUrlSeq = 0;
  URL.createObjectURL = createObjectURL as unknown as typeof URL.createObjectURL;
  URL.revokeObjectURL = revokeObjectURL as unknown as typeof URL.revokeObjectURL;

  vi.mocked(api.listShoots).mockResolvedValue([
    { shoot: SHOOT, photo_count: 3, preview_count: 3, first_capture_epoch: null, last_capture_epoch: null },
  ]);
  vi.mocked(api.listPhotos).mockResolvedValue({
    items: [makePhoto(1), makePhoto(2), makePhoto(3)],
    limit: 400,
    offset: 0,
    next_offset: null,
  });
  vi.mocked(api.getShootOptions).mockImplementation(async (shoot) => ({ shoot, ignore_eyes: false, options: {} }));
  vi.mocked(api.listJobs).mockResolvedValue([]);
  vi.mocked(api.listPendingLrRejects).mockResolvedValue([]);
  vi.mocked(api.subscribeJobEvents).mockReturnValue(() => {});

  vi.mocked(api.getHdrRecipe).mockImplementation(async (photoId) => recipeResponse(photoId));
  vi.mocked(api.saveHdrRecipe).mockImplementation(async (photoId, recipe) =>
    recipeResponse(photoId, { saved: true, recipe: { ...DEFAULT_HDR_RECIPE, ...recipe } }),
  );
  vi.mocked(api.deleteHdrRecipe).mockImplementation(async (photoId) => recipeResponse(photoId));
  vi.mocked(api.renderHdrPreview).mockImplementation(async () => previewResult());
  vi.mocked(api.startHdrExportJob).mockResolvedValue({ job_id: "job-hdr-0001", status: "queued", photo_count: 1 });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// -- helpers -----------------------------------------------------------------------------

async function renderApp() {
  const view = render(<App />);
  await screen.findByTestId("grid-photo-3");
  await waitFor(() => expect(screen.getByTestId("grid-photo-1")).toHaveAttribute("aria-selected", "true"));
  return view;
}

/** A key pressed on the page itself, not inside a control. */
function press(key: string) {
  fireEvent.keyDown(document.body, { key });
}

function stageImage(): HTMLImageElement {
  return screen.getByTestId("hdr-stage-image") as HTMLImageElement;
}

function slider(name: string): HTMLInputElement {
  return within(screen.getByTestId("hdr-studio-panel")).getByRole("slider", { name }) as HTMLInputElement;
}

function previewCalls() {
  return vi.mocked(api.renderHdrPreview).mock.calls;
}

/** Opens the studio on the first photo and waits for its first render to be on the stage. */
async function openStudio() {
  await renderApp();
  press("h");
  await waitFor(() => expect(stageImage()).toHaveAttribute("src", "blob:hdr-1"));
}

/** jsdom's PointerEvent drops clientX; a MouseEvent of the same type carries it. */
function pointer(el: Element, type: string, clientX = 0) {
  fireEvent(el, new MouseEvent(type, { bubbles: true, cancelable: true, clientX }));
}

/** Longer than the debounce: whatever was scheduled has fired. */
async function settleDebounce() {
  await act(async () => {
    await new Promise((r) => setTimeout(r, HDR_PREVIEW_DEBOUNCE_MS + 80));
  });
}

// ---------------------------------------------------------------------------

describe("opening the HDR Studio", () => {
  it("H opens the loupe with the studio, loads the recipe and shows the HDR render in a plain <img>", async () => {
    const first = deferred<HdrPreviewResult>();
    vi.mocked(api.renderHdrPreview).mockReturnValueOnce(first.promise);
    await renderApp();
    expect(screen.getByRole("complementary", { name: "光学检视" })).toBeInTheDocument();

    press("h");
    const panel = await screen.findByTestId("hdr-studio-panel");
    expect(panel).toHaveAccessibleName("HDR 暗房");
    expect(screen.getByTestId("loupe-hud")).toBeInTheDocument();
    // the studio's panel takes the inspector's place
    expect(screen.queryByRole("complementary", { name: "光学检视" })).not.toBeInTheDocument();

    // until the first render arrives the ICC preview stands in, under the decoding badge
    expect(stageImage().getAttribute("src")).toMatch(/^\/api\/v1\/photos\/1\/preview\?k=/);
    expect(stageImage()).toHaveAttribute("data-hdr", "false");
    expect(screen.getByTestId("hdr-decoding-badge")).toHaveTextContent("正在解码 16-bit 线性 RAW…");

    await waitFor(() => expect(api.renderHdrPreview).toHaveBeenCalledTimes(1));
    expect(vi.mocked(api.getHdrRecipe).mock.calls[0]![0]).toBe(1);
    const [photoId, body, opts] = previewCalls()[0]!;
    expect(photoId).toBe(1);
    expect(body).toEqual({ ...DEFAULT_HDR_RECIPE, max_long_side: 1600 });
    expect(opts?.signal).toBeInstanceOf(AbortSignal);

    await act(async () => first.resolve(previewResult()));
    const img = stageImage();
    expect(img.tagName).toBe("IMG");
    expect(img).toHaveAttribute("src", "blob:hdr-1");
    expect(img).toHaveAttribute("data-hdr", "true");
    expect(img).toHaveAccessibleName("DSC01001");
    expect(screen.queryByTestId("hdr-decoding-badge")).not.toBeInTheDocument();
    // the HDR photo is never drawn through a canvas
    expect(screen.getByRole("main").querySelector("canvas")).toBeNull();

    expect(screen.getByTestId("hdr-meta-headroom")).toHaveTextContent("+1.84 EV");
    expect(screen.getByTestId("hdr-meta-peak")).toHaveTextContent("3.21×");
  });

  it("the HDR toolbar button toggles the studio and Escape peels it before the loupe", async () => {
    await renderApp();
    press("l");
    const toggle = () => screen.getByRole("button", { name: /^HDR/ });
    expect(toggle()).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByTestId("hdr-studio-panel")).not.toBeInTheDocument();

    fireEvent.click(toggle());
    expect(await screen.findByTestId("hdr-studio-panel")).toBeInTheDocument();
    expect(toggle()).toHaveAttribute("aria-pressed", "true");
    // the 1:1 crop and peaking belong to the plain loupe
    expect(screen.queryByRole("button", { name: /1:1 放大/ })).not.toBeInTheDocument();

    press("Escape");
    expect(screen.queryByTestId("hdr-studio-panel")).not.toBeInTheDocument();
    expect(screen.getByTestId("loupe-hud")).toBeInTheDocument();
    expect(screen.getByRole("complementary", { name: "光学检视" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "DSC01001" }).getAttribute("src")).toContain("/photos/1/preview");

    press("H");
    expect(await screen.findByTestId("hdr-studio-panel")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "关闭 HDR 暗房" }));
    expect(screen.queryByTestId("hdr-studio-panel")).not.toBeInTheDocument();

    press("Escape");
    expect(screen.getByTestId("virtual-grid")).toBeInTheDocument();
  });

  it("leaving the loupe closes the studio for good and drops a 1:1 zoom on the way in", async () => {
    await renderApp();
    press("z");
    expect(screen.getByRole("img", { name: "DSC01001" }).getAttribute("src")).toContain("/focus-crop");
    press("h");
    await waitFor(() => expect(stageImage()).toHaveAttribute("src", "blob:hdr-1"));
    // Z has no crop to show in the studio
    press("z");
    expect(stageImage()).toHaveAttribute("src", "blob:hdr-1");

    press("g");
    expect(screen.getByTestId("virtual-grid")).toBeInTheDocument();
    press("l");
    expect(screen.queryByTestId("hdr-studio-panel")).not.toBeInTheDocument();
    expect(screen.getByRole("img", { name: "DSC01001" }).getAttribute("src")).toContain("/photos/1/preview");
  });

  it("stepping to another photo aborts the stale requests and loads that photo's recipe", async () => {
    const slow = deferred<HdrRecipeResponse>();
    vi.mocked(api.getHdrRecipe).mockReturnValueOnce(slow.promise);
    await renderApp();
    press("h");
    await waitFor(() => expect(api.getHdrRecipe).toHaveBeenCalledTimes(1));
    const staleSignal = vi.mocked(api.getHdrRecipe).mock.calls[0]![1]!.signal!;
    expect(staleSignal.aborted).toBe(false);

    press("ArrowRight");
    expect(staleSignal.aborted).toBe(true);
    await waitFor(() => expect(stageImage()).toHaveAttribute("src", "blob:hdr-1"));
    expect(stageImage()).toHaveAccessibleName("DSC01002");
    expect(vi.mocked(api.getHdrRecipe).mock.calls[1]![0]).toBe(2);

    // the first photo's late answer changes nothing
    await act(async () => slow.resolve(recipeResponse(1, { saved: true, recipe: PRESETS.night_neon! })));
    expect(previewCalls()).toHaveLength(1);
    expect(previewCalls()[0]![0]).toBe(2);
    expect(slider("HDR 亮度上限 (EV)").value).toBe("2");
  });

  it("falls back to the default recipe when the recipe cannot be read", async () => {
    vi.mocked(api.getHdrRecipe).mockRejectedValueOnce(new api.ApiError(500, "db down"));
    await openStudio();
    expect(screen.getByRole("alert")).toHaveTextContent("读取配方失败，已使用默认参数：db down");
    expect(previewCalls()[0]![1]).toEqual({ ...DEFAULT_HDR_RECIPE, max_long_side: 1600 });
    // without the server's presets there is nothing to apply
    expect(screen.getByRole("button", { name: "自然 HDR" })).toBeDisabled();
  });

  it("keeps the ICC preview and says so when the render fails", async () => {
    vi.mocked(api.renderHdrPreview).mockRejectedValueOnce(new api.ApiError(422, "RAW 不可读"));
    await renderApp();
    press("h");
    expect(await screen.findByRole("alert")).toHaveTextContent("HDR 预览失败：RAW 不可读");
    expect(stageImage().getAttribute("src")).toContain("/photos/1/preview");
    expect(createObjectURL).not.toHaveBeenCalled();
  });
});

describe("presets, sliders and the debounced preview", () => {
  it("a preset moves the sliders and renders once, after the debounce", async () => {
    await openStudio();
    expect(previewCalls()).toHaveLength(1);

    const vivid = screen.getByRole("button", { name: "日光通透" });
    fireEvent.click(vivid);
    expect(vivid).toHaveAttribute("aria-pressed", "true");
    expect(slider("HDR 亮度上限 (EV)").value).toBe("2.4");
    expect(slider("高光").value).toBe("-0.2");
    expect(slider("饱和度").value).toBe("0.12");
    expect(screen.getByTestId("hdr-value-hdr_headroom_ev")).toHaveTextContent("2.4");
    expect(screen.getByTestId("hdr-value-highlights")).toHaveTextContent("-0.20");
    expect(screen.getByTestId("hdr-value-shadows")).toHaveTextContent("+0.20");
    // debounced: nothing was sent yet
    expect(previewCalls()).toHaveLength(1);

    await settleDebounce();
    expect(previewCalls()).toHaveLength(2);
    expect(previewCalls()[1]![1]).toEqual({ ...PRESETS.vivid_daylight, max_long_side: 1600 });
    await waitFor(() => expect(stageImage()).toHaveAttribute("src", "blob:hdr-2"));
  });

  it("a burst of edits sends only the last recipe", async () => {
    await openStudio();
    fireEvent.click(screen.getByRole("button", { name: "夜景霓虹" }));
    fireEvent.change(slider("曝光 (EV)"), { target: { value: "0.35" } });
    fireEvent.change(slider("曝光 (EV)"), { target: { value: "0.4" } });
    fireEvent.change(slider("阴影"), { target: { value: "-0.3" } });
    expect(screen.getByTestId("hdr-value-exposure_ev")).toHaveTextContent("+0.40");
    // a hand-moved slider is no longer the preset
    expect(screen.getByRole("button", { name: "夜景霓虹" })).toHaveAttribute("aria-pressed", "false");

    await settleDebounce();
    expect(previewCalls()).toHaveLength(2);
    expect(previewCalls()[1]![1]).toEqual({
      ...PRESETS.night_neon,
      exposure_ev: 0.4,
      shadows: -0.3,
      preset: null,
      max_long_side: 1600,
    });
  });

  it("a newer edit aborts the render in flight and its late answer is dropped", async () => {
    await openStudio();
    const stuck = deferred<HdrPreviewResult>();
    vi.mocked(api.renderHdrPreview).mockReturnValueOnce(stuck.promise);

    fireEvent.change(slider("对比度"), { target: { value: "0.2" } });
    await settleDebounce();
    expect(previewCalls()).toHaveLength(2);
    const inFlight = previewCalls()[1]![2]!.signal!;
    expect(inFlight.aborted).toBe(false);

    fireEvent.change(slider("对比度"), { target: { value: "0.3" } });
    expect(inFlight.aborted).toBe(true);
    await settleDebounce();
    expect(previewCalls()).toHaveLength(3);
    expect(previewCalls()[2]![1]).toMatchObject({ contrast: 0.3 });
    await waitFor(() => expect(stageImage()).toHaveAttribute("src", "blob:hdr-2"));

    await act(async () => stuck.resolve(previewResult()));
    expect(stageImage()).toHaveAttribute("src", "blob:hdr-2");
    expect(createObjectURL).toHaveBeenCalledTimes(2);
  });

  it("double-click resets one slider; an unchanged value sends nothing", async () => {
    await openStudio();
    fireEvent.change(slider("色温微调"), { target: { value: "0.5" } });
    expect(screen.getByTestId("hdr-value-wb_temp")).toHaveTextContent("+0.50");
    await settleDebounce();
    expect(previewCalls()).toHaveLength(2);

    fireEvent.doubleClick(slider("色温微调"));
    expect(slider("色温微调").value).toBe("0");
    expect(screen.getByTestId("hdr-value-wb_temp")).toHaveTextContent("0.00");
    await settleDebounce();
    expect(previewCalls()).toHaveLength(3);

    fireEvent.doubleClick(slider("色温微调"));
    await settleDebounce();
    expect(previewCalls()).toHaveLength(3);
  });

  it("a focused slider keeps its arrow keys but not H, \\ or Escape", async () => {
    await openStudio();
    const exposure = slider("曝光 (EV)");
    exposure.focus();

    fireEvent.keyDown(exposure, { key: "ArrowRight" });
    expect(stageImage()).toHaveAccessibleName("DSC01001");

    fireEvent.keyDown(exposure, { key: "\\" });
    expect(screen.getByTestId("hdr-split-sdr")).toBeInTheDocument();

    fireEvent.keyDown(exposure, { key: "Escape" });
    expect(screen.queryByTestId("hdr-studio-panel")).not.toBeInTheDocument();
    expect(screen.getByTestId("loupe-hud")).toBeInTheDocument();
  });
});

describe("recipe actions", () => {
  it("保存配方 PUTs the sliders and 重置 DELETEs the saved recipe", async () => {
    await openStudio();
    const status = screen.getByTestId("hdr-recipe-status");
    expect(status).toHaveTextContent("默认参数（未保存）");

    fireEvent.change(slider("曝光 (EV)"), { target: { value: "0.5" } });
    expect(status).toHaveTextContent("有未保存的调整");
    fireEvent.click(screen.getByRole("button", { name: "保存配方" }));
    await waitFor(() => expect(api.saveHdrRecipe).toHaveBeenCalledTimes(1));
    expect(vi.mocked(api.saveHdrRecipe).mock.calls[0]!.slice(0, 2)).toEqual([
      1,
      { ...DEFAULT_HDR_RECIPE, exposure_ev: 0.5 },
    ]);
    expect(await screen.findByText("已保存 HDR 配方")).toBeInTheDocument();
    expect(status).toHaveTextContent("配方已保存");
    expect(screen.getByRole("button", { name: "保存配方" })).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "重置" }));
    await waitFor(() => expect(api.deleteHdrRecipe).toHaveBeenCalledTimes(1));
    expect(vi.mocked(api.deleteHdrRecipe).mock.calls[0]![0]).toBe(1);
    expect(await screen.findByText("已重置 HDR 配方")).toBeInTheDocument();
    expect(slider("曝光 (EV)").value).toBe("0");
    expect(status).toHaveTextContent("默认参数（未保存）");
  });

  it("重置 without a saved recipe only puts the sliders back", async () => {
    await openStudio();
    fireEvent.click(screen.getByRole("button", { name: "自然 HDR" }));
    expect(slider("HDR 亮度上限 (EV)").value).toBe("1.6");

    fireEvent.click(screen.getByRole("button", { name: "重置" }));
    expect(await screen.findByText("已恢复默认 HDR 参数")).toBeInTheDocument();
    expect(api.deleteHdrRecipe).not.toHaveBeenCalled();
    expect(slider("HDR 亮度上限 (EV)").value).toBe("2");
    expect(screen.getByRole("button", { name: "自然 HDR" })).toHaveAttribute("aria-pressed", "false");
  });

  it("a failed save says so and keeps the edits unsaved", async () => {
    vi.mocked(api.saveHdrRecipe).mockRejectedValueOnce(new api.ApiError(503, "db busy"));
    await openStudio();
    fireEvent.change(slider("高光"), { target: { value: "-0.4" } });
    fireEvent.click(screen.getByRole("button", { name: "保存配方" }));
    expect(await screen.findByText("保存 HDR 配方失败")).toBeInTheDocument();
    expect(screen.getByTestId("hdr-recipe-status")).toHaveTextContent("有未保存的调整");
    expect(slider("高光").value).toBe("-0.4");
  });

  it("the download saves unsaved edits first, then starts the browser download", async () => {
    const hrefs: string[] = [];
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      hrefs.push(this.getAttribute("href") ?? "");
      // the recipe is on the server before the download starts
      expect(api.saveHdrRecipe).toHaveBeenCalledTimes(1);
    });
    await openStudio();
    fireEvent.change(slider("饱和度"), { target: { value: "0.2" } });
    const download = screen.getByRole("button", { name: "下载全尺寸 Ultra HDR (.jpg)" });

    fireEvent.click(download);
    await waitFor(() => expect(click).toHaveBeenCalledTimes(1));
    expect(vi.mocked(api.saveHdrRecipe).mock.calls[0]![1]).toMatchObject({ saturation: 0.2 });
    expect(hrefs).toEqual(["/api/v1/photos/1/hdr/download?quality=92"]);

    // nothing changed since: the second download does not save again
    await waitFor(() => expect(download).toBeEnabled());
    fireEvent.click(download);
    await waitFor(() => expect(click).toHaveBeenCalledTimes(2));
    expect(api.saveHdrRecipe).toHaveBeenCalledTimes(1);
  });

  it("does not download when the save before it fails", async () => {
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    vi.mocked(api.saveHdrRecipe).mockRejectedValueOnce(new api.ApiError(503, "db busy"));
    await openStudio();
    fireEvent.change(slider("饱和度"), { target: { value: "0.2" } });
    fireEvent.click(screen.getByRole("button", { name: "下载全尺寸 Ultra HDR (.jpg)" }));
    expect(await screen.findByText("保存 HDR 配方失败")).toBeInTheDocument();
    expect(click).not.toHaveBeenCalled();
  });

  it("offers the NAS export only when the server has an export folder", async () => {
    await openStudio();
    expect(screen.queryByRole("button", { name: "导出到 NAS 目录" })).not.toBeInTheDocument();
  });

  it("导出到 NAS 目录 queues an hdr-export job for the photo", async () => {
    vi.mocked(api.getHdrRecipe).mockImplementation(async (photoId) =>
      recipeResponse(photoId, { export_dir_configured: true, saved: true }),
    );
    await openStudio();
    fireEvent.click(screen.getByRole("button", { name: "导出到 NAS 目录" }));
    await waitFor(() => expect(api.startHdrExportJob).toHaveBeenCalledTimes(1));
    expect(vi.mocked(api.startHdrExportJob).mock.calls[0]![0]).toEqual({ photo_ids: [1] });
    expect(await screen.findByText("已排队：导出到 NAS 目录")).toBeInTheDocument();
    expect(api.saveHdrRecipe).not.toHaveBeenCalled();
  });
});

describe("SDR / HDR split compare", () => {
  it("\\ and the toolbar button lay the SDR base rendition over the left of the same JPEG", async () => {
    await openStudio();
    expect(screen.queryByTestId("hdr-split-sdr")).not.toBeInTheDocument();
    expect(screen.queryByText("SDR 回退")).not.toBeInTheDocument();

    press("\\");
    const sdr = screen.getByTestId("hdr-split-sdr") as HTMLImageElement;
    const hdr = stageImage();
    expect(sdr.tagName).toBe("IMG");
    expect(sdr).toHaveAttribute("src", "blob:hdr-1");
    expect(hdr).toHaveAttribute("src", "blob:hdr-1");
    expect(sdr.parentElement).toBe(hdr.parentElement);
    // CSS dynamic-range-limit: standard holds the left layer to the SDR base; the HDR layer is free
    expect((sdr.style as unknown as Record<string, string>).dynamicRangeLimit).toBe("standard");
    expect(sdr).toHaveAttribute("data-dynamic-range-limit", "standard");
    expect((hdr.style as unknown as Record<string, string | undefined>).dynamicRangeLimit).toBeFalsy();
    expect(sdr.style.clipPath).toBe("inset(0 50% 0 0)");
    expect(screen.getByText("SDR 回退")).toBeInTheDocument();
    expect(screen.getByText("HDR Gain Map")).toBeInTheDocument();

    const divider = screen.getByTestId("hdr-split-divider");
    expect(divider).toHaveStyle({ left: "50%" });
    fireEvent.change(screen.getByRole("slider", { name: "分屏位置" }), { target: { value: "30" } });
    expect(divider).toHaveStyle({ left: "30%" });
    expect(sdr.style.clipPath).toBe("inset(0 70% 0 0)");
    expect(divider).toHaveAttribute("aria-valuenow", "30");

    const toggle = screen.getByRole("button", { name: /分屏对比/ });
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(toggle);
    expect(screen.queryByTestId("hdr-split-sdr")).not.toBeInTheDocument();
    expect(screen.queryByText("HDR Gain Map")).not.toBeInTheDocument();
  });

  it("dragging the divider moves the split with the pointer", async () => {
    await openStudio();
    press("\\");
    const divider = screen.getByTestId("hdr-split-divider");
    vi.spyOn(divider.parentElement!, "getBoundingClientRect").mockReturnValue({
      left: 100,
      top: 0,
      width: 800,
      height: 600,
      right: 900,
      bottom: 600,
      x: 100,
      y: 0,
      toJSON: () => ({}),
    });

    // a move without a press is not a drag
    pointer(divider, "pointermove", 300);
    expect(divider).toHaveStyle({ left: "50%" });

    pointer(divider, "pointerdown", 500);
    pointer(divider, "pointermove", 300);
    expect(divider).toHaveStyle({ left: "25%" });
    // clamped to the frame
    pointer(divider, "pointermove", 5000);
    expect(divider).toHaveStyle({ left: "100%" });
    pointer(divider, "pointerup");
    pointer(divider, "pointermove", 300);
    expect(divider).toHaveStyle({ left: "100%" });
  });

  it("\\ does nothing outside the studio", async () => {
    await renderApp();
    press("l");
    press("\\");
    expect(screen.queryByTestId("hdr-split-sdr")).not.toBeInTheDocument();
    expect(screen.queryByTestId("hdr-studio-panel")).not.toBeInTheDocument();
  });
});

describe("display capability badge", () => {
  it("says the HDR display is active when (dynamic-range: high) matches, and follows a change", async () => {
    const media = stubMatchMedia(true);
    await openStudio();
    const badge = screen.getByTestId("hdr-display-badge");
    expect(media.matchMedia).toHaveBeenCalledWith("(dynamic-range: high)");
    expect(badge).toHaveTextContent("HDR 显示器已激活");
    expect(badge).toHaveAttribute("data-hdr-display", "true");

    // the window moved to an SDR screen
    act(() => media.set(false));
    expect(badge).toHaveTextContent("SDR 屏幕（显示 SDR 回退，导出仍含 HDR Gain Map）");

    press("h");
    expect(media.listeners.size).toBe(0);
  });

  it("says SDR on an SDR screen and without matchMedia at all", async () => {
    stubMatchMedia(false);
    await openStudio();
    expect(screen.getByTestId("hdr-display-badge")).toHaveTextContent(
      "SDR 屏幕（显示 SDR 回退，导出仍含 HDR Gain Map）",
    );
    expect(screen.queryByText("HDR 显示器已激活")).not.toBeInTheDocument();
  });

  it("falls back to SDR when the browser has no matchMedia", async () => {
    vi.stubGlobal("matchMedia", undefined);
    await openStudio();
    expect(screen.getByTestId("hdr-display-badge")).toHaveAttribute("data-hdr-display", "false");
  });
});

describe("object URL hygiene", () => {
  it("revokes the replaced URL on every swap and the last one when the studio closes", async () => {
    await openStudio();
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).not.toHaveBeenCalled();

    fireEvent.change(slider("曝光 (EV)"), { target: { value: "1" } });
    await waitFor(() => expect(stageImage()).toHaveAttribute("src", "blob:hdr-2"));
    expect(revokeObjectURL.mock.calls).toEqual([["blob:hdr-1"]]);

    press("h");
    expect(screen.queryByTestId("hdr-studio-panel")).not.toBeInTheDocument();
    expect(revokeObjectURL.mock.calls).toEqual([["blob:hdr-1"], ["blob:hdr-2"]]);
  });

  it("revokes the previous photo's URL when stepping and the current one on unmount", async () => {
    const view = await renderApp();
    press("h");
    await waitFor(() => expect(stageImage()).toHaveAttribute("src", "blob:hdr-1"));

    press("ArrowRight");
    expect(revokeObjectURL.mock.calls).toEqual([["blob:hdr-1"]]);
    // the next photo starts on its own ICC preview, never on the previous photo's render
    expect(stageImage().getAttribute("src")).toContain("/photos/2/preview");
    await waitFor(() => expect(stageImage()).toHaveAttribute("src", "blob:hdr-2"));

    view.unmount();
    expect(revokeObjectURL.mock.calls).toEqual([["blob:hdr-1"], ["blob:hdr-2"]]);
    expect(createObjectURL).toHaveBeenCalledTimes(2);
  });

  it("aborts the render in flight on unmount and creates no URL for it", async () => {
    const stuck = deferred<HdrPreviewResult>();
    vi.mocked(api.renderHdrPreview).mockReturnValueOnce(stuck.promise);
    const view = await renderApp();
    press("h");
    await waitFor(() => expect(api.renderHdrPreview).toHaveBeenCalledTimes(1));
    const signal = previewCalls()[0]![2]!.signal!;

    view.unmount();
    expect(signal.aborted).toBe(true);
    await act(async () => stuck.resolve(previewResult()));
    expect(createObjectURL).not.toHaveBeenCalled();
  });
});

describe("helpers and documentation", () => {
  it("formats readouts with a sign and never as -0", () => {
    expect(formatHdrValue(0.35, { digits: 2, signed: true })).toBe("+0.35");
    expect(formatHdrValue(-0.2, { digits: 2, signed: true })).toBe("-0.20");
    expect(formatHdrValue(-0.001, { digits: 2, signed: true })).toBe("0.00");
    expect(formatHdrValue(2.4, { digits: 1, signed: false })).toBe("2.4");
  });

  it("compares recipes by value, preset included", () => {
    expect(hdrRecipesEqual(DEFAULT_HDR_RECIPE, { ...DEFAULT_HDR_RECIPE, exposure_ev: 1e-9 })).toBe(true);
    expect(hdrRecipesEqual(DEFAULT_HDR_RECIPE, { ...DEFAULT_HDR_RECIPE, exposure_ev: 0.05 })).toBe(false);
    expect(hdrRecipesEqual(DEFAULT_HDR_RECIPE, { ...DEFAULT_HDR_RECIPE, preset: "natural" })).toBe(false);
  });

  it("documents H and \\ in the shortcuts modal", async () => {
    const items = SHORTCUT_GROUPS.flatMap((g) => g.items);
    expect(items).toContainEqual(["H", "开启/关闭 HDR 暗房面板"]);
    expect(items).toContainEqual(["\\", "HDR / SDR 分屏对比（HDR 面板内）"]);

    await renderApp();
    press("?");
    const dialog = screen.getByRole("dialog", { name: "键盘快捷键" });
    expect(within(dialog).getByText("开启/关闭 HDR 暗房面板")).toBeInTheDocument();
    // the modal owns the keyboard: H does not open the studio under it
    press("h");
    expect(screen.queryByTestId("hdr-studio-panel")).not.toBeInTheDocument();
  });
});
