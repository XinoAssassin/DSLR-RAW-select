import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  ApiError,
  buildQuery,
  getShootOptions,
  listPhotos,
  markPhoto,
  photoFocusCropUrl,
  photoPreviewUrl,
  photoThumbUrl,
  prefetchPhotoNeighbors,
  resetPrefetchCache,
  searchPhotos,
  setSceneCategory,
  shortCacheKey,
  startScan,
} from "./client";
import type { PhotoView } from "./types";

const SHA = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function lastCall(): { url: URL; init: RequestInit } {
  const [url, init] = fetchMock.mock.calls.at(-1)!;
  return { url: new URL(String(url), "http://localhost"), init: init as RequestInit };
}

describe("listPhotos", () => {
  it("sends the filters as query parameters and skips unset ones", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ items: [], limit: 50, offset: 100, next_offset: null }));
    const res = await listPhotos({
      shoot: "2025-05-17",
      tier: "reject_hard",
      deletable: true,
      has_companion_non_raw: false,
      has_redundant_arw_dng: null,
      limit: 50,
      offset: 100,
    });
    const { url, init } = lastCall();
    expect(url.pathname).toBe("/api/v1/photos");
    expect(Object.fromEntries(url.searchParams)).toEqual({
      shoot: "2025-05-17",
      tier: "reject_hard",
      deletable: "true",
      has_companion_non_raw: "false",
      limit: "50",
      offset: "100",
    });
    expect(init.method ?? "GET").toBe("GET");
    expect(res.next_offset).toBeNull();
  });

  it("has no query string without parameters", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ items: [], limit: 200, offset: 0, next_offset: null }));
    await listPhotos();
    expect(String(fetchMock.mock.calls[0]![0])).toBe("/api/v1/photos");
  });
});

describe("ApiError", () => {
  it("carries the status and FastAPI's string detail", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ detail: "no photos in shoot 'x'" }, 404));
    const err = await getShootOptions("x").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toBeInstanceOf(Error);
    expect((err as ApiError).status).toBe(404);
    expect((err as ApiError).detail).toBe("no photos in shoot 'x'");
    expect((err as ApiError).message).toContain("404");
  });

  it("joins validation error messages from a 422", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(
        {
          detail: [
            { loc: ["body", "user_pick"], msg: "Input should be less than or equal to 1", type: "x" },
            { loc: ["body", "user_stars"], msg: "Input should be a valid integer", type: "y" },
          ],
        },
        422,
      ),
    );
    const err = (await markPhoto(1, { user_pick: 1 }).catch((e: unknown) => e)) as ApiError;
    expect(err.status).toBe(422);
    expect(err.detail).toBe(
      "user_pick: Input should be less than or equal to 1; user_stars: Input should be a valid integer",
    );
  });

  it("falls back to the body text or status text without JSON", async () => {
    fetchMock.mockResolvedValueOnce(new Response("Bad Gateway from proxy", { status: 502 }));
    const a = (await getShootOptions("x").catch((e: unknown) => e)) as ApiError;
    expect(a.status).toBe(502);
    expect(a.detail).toBe("Bad Gateway from proxy");

    fetchMock.mockResolvedValueOnce(new Response(null, { status: 503, statusText: "Service Unavailable" }));
    const b = (await getShootOptions("x").catch((e: unknown) => e)) as ApiError;
    expect(b.status).toBe(503);
    expect(b.detail).toBe("Service Unavailable");
  });

  it("reports a network failure as status 0", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    const err = (await getShootOptions("x").catch((e: unknown) => e)) as ApiError;
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(0);
    expect(err.detail).toContain("Failed to fetch");
  });
});

describe("POST helpers", () => {
  it("markPhoto posts the JSON payload", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ photo_id: 42, user_pick: -1, user_stars: null, accepted_suggestion: false, updated_at: null }),
    );
    const res = await markPhoto(42, { user_pick: -1 });
    const { url, init } = lastCall();
    expect(url.pathname).toBe("/api/v1/photos/42/mark");
    expect(init.method).toBe("POST");
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
    expect(JSON.parse(String(init.body))).toEqual({ user_pick: -1 });
    expect(res.user_pick).toBe(-1);
  });

  it("encodes path segments", async () => {
    fetchMock.mockResolvedValue(jsonResponse({}));
    await setSceneCategory("2025/05 婚礼", "s#3", "landscape");
    const raw = String(fetchMock.mock.calls[0]![0]);
    expect(raw).toBe(
      `/api/v1/shoots/${encodeURIComponent("2025/05 婚礼")}/scenes/s%233/category`,
    );
    expect(JSON.parse(String(lastCall().init.body))).toEqual({ category: "landscape" });
  });

  it("startScan sends the request body as given", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ job_id: "j", status: "queued", target_dir: null, retry_failed: false, mode: "cull" }, 202),
    );
    const res = await startScan({ target_dir: "2026/2026-12-06", mode: "ingest_only" });
    expect(JSON.parse(String(lastCall().init.body))).toEqual({
      target_dir: "2026/2026-12-06",
      mode: "ingest_only",
    });
    expect(res.status).toBe("queued");
  });
});

describe("searchPhotos", () => {
  it("URL-encodes Chinese queries and round-trips them", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ query: "海边 日落 人像", model: "m", items: [] }));
    await searchPhotos({ q: "海边 日落 人像", shoot: "2025-05-17", limit: 80 });
    const raw = String(fetchMock.mock.calls[0]![0]);
    expect(raw).not.toMatch(/[一-鿿]/);
    expect(raw).toContain("q=%E6%B5%B7%E8%BE%B9+%E6%97%A5%E8%90%BD+%E4%BA%BA%E5%83%8F");
    const { url } = lastCall();
    expect(url.pathname).toBe("/api/v1/search");
    expect(url.searchParams.get("q")).toBe("海边 日落 人像");
    expect(url.searchParams.get("shoot")).toBe("2025-05-17");
    expect(url.searchParams.get("limit")).toBe("80");
    expect(url.searchParams.has("tier")).toBe(false);
  });

  it("escapes reserved characters in the query", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ query: "", model: "m", items: [] }));
    await searchPhotos({ q: "a&b=c?#" });
    expect(lastCall().url.searchParams.get("q")).toBe("a&b=c?#");
  });
});

describe("buildQuery", () => {
  it("drops undefined, null and empty strings and keeps false and 0", () => {
    expect(buildQuery({ a: undefined, b: null, c: "", d: false, e: 0 })).toBe("?d=false&e=0");
    expect(buildQuery({})).toBe("");
  });
});

describe("cache-keyed URL builders", () => {
  it("appends the short content key", () => {
    expect(photoThumbUrl(7, `thumbs/01/23/${SHA}_thumb.webp`)).toBe(
      "/api/v1/photos/7/thumb?k=0123456789abcdef",
    );
    expect(photoPreviewUrl(7, `previews/01/23/${SHA}_orig.jpg`)).toBe(
      "/api/v1/photos/7/preview?k=0123456789abcdef",
    );
    expect(photoFocusCropUrl(7, `previews/01/23/${SHA}_crop.jpg`)).toBe(
      "/api/v1/photos/7/focus-crop?k=0123456789abcdef",
    );
  });

  it("omits the key when there is none", () => {
    expect(photoThumbUrl(7)).toBe("/api/v1/photos/7/thumb");
    expect(photoPreviewUrl(7, null)).toBe("/api/v1/photos/7/preview");
    expect(photoFocusCropUrl(7, "")).toBe("/api/v1/photos/7/focus-crop");
  });

  it("changes the URL when the content changes", () => {
    const other = `ffff${SHA.slice(4)}`;
    expect(photoPreviewUrl(1, `previews/a/b/${SHA}_orig.jpg`)).not.toBe(
      photoPreviewUrl(1, `previews/a/b/${other}_orig.jpg`),
    );
  });

  it("shortCacheKey takes the basename's stem", () => {
    expect(shortCacheKey("abc.jpg")).toBe("abc");
    expect(shortCacheKey(`x/y/${SHA}_srgb.jpg`)).toBe("0123456789abcdef");
    expect(shortCacheKey(undefined)).toBe("");
  });
});

describe("prefetchPhotoNeighbors", () => {
  function photo(id: number, withCrop = true): PhotoView {
    return {
      id,
      preview_orig_key: `previews/a/b/${id.toString(16).padStart(16, "0")}_orig.jpg`,
      focus_crop_key: withCrop ? `previews/a/b/${(id + 1000).toString(16).padStart(16, "0")}_crop.jpg` : null,
    } as PhotoView;
  }

  let created: string[];

  beforeEach(() => {
    resetPrefetchCache();
    created = [];
    class FakeImage {
      decoding = "auto";
      set src(v: string) {
        created.push(v);
      }
    }
    vi.stubGlobal("Image", FakeImage);
  });

  it("loads the next three and the previous photo, once each", () => {
    const photos = Array.from({ length: 10 }, (_, i) => photo(i, i !== 6));
    prefetchPhotoNeighbors(photos, 4);
    const ids = created.map((u) => Number(/photos\/(\d+)\//.exec(u)![1]));
    expect(new Set(ids)).toEqual(new Set([5, 6, 7, 3]));
    // 4 previews + 3 crops (photo 6 has none)
    expect(created).toHaveLength(7);
    expect(created.filter((u) => u.includes("/focus-crop")).length).toBe(3);

    prefetchPhotoNeighbors(photos, 4);
    expect(created).toHaveLength(7);
  });

  it("stays bounded and ignores bad indexes", () => {
    const photos = Array.from({ length: 400 }, (_, i) => photo(i));
    prefetchPhotoNeighbors(photos, -1);
    prefetchPhotoNeighbors(photos, 400);
    expect(created).toHaveLength(0);
    for (let i = 0; i < 400; i += 1) prefetchPhotoNeighbors(photos, i);
    // every URL is requested once; the bounded set only forgets old ones
    expect(new Set(created).size).toBe(created.length);
  });

  it("no-ops without Image", () => {
    vi.stubGlobal("Image", undefined);
    expect(() => prefetchPhotoNeighbors([photo(1), photo(2)], 0)).not.toThrow();
    expect(created).toHaveLength(0);
  });
});
