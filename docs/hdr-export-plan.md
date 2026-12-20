# Plan: In-App Single-RAW Display HDR (`Ultra HDR` Gain Map) Workflow

> **Status**: M4-A (engine + CLI), M4-B (PostgreSQL `0003_hdr_recipes.sql` + LRU preview/download API + worker `hdr_export` job), and M4-C (Darkroom Web UI HDR Studio with live Gain Map preview & SDR/HDR split compare) are implemented; M4-D remains optional. The gain-map JPEG is written in pure Python (NumPy/OpenCV/`struct`), without requiring `libultrahdr`.
> **Scope**: Non-destructive, interactive single-RAW Display HDR editing and export built directly into `rawselect`, without requiring Lightroom.

---

## 1. Motivation & Goal

Modern DSLR sensors (e.g. Sony A7R3 14-bit ARW, ~14.7 EV dynamic range) capture 2–4 stops of highlight detail above standard SDR white that are discarded during normal 8-bit sRGB/Adobe RGB preview generation. Modern phones (iOS / Android), HDR monitors, browsers (Chrome / Edge / Safari), and photo managers (Immich) natively render **ISO 21496-1 Ultra HDR JPEG (Gain Map)** images:

- On **HDR displays**: specular highlights, sunlight, skies, water reflections, and night neon glow naturally at `+1` to `+4 EV` above SDR white.
- On **SDR displays**: the embedded SDR base JPEG renders cleanly with zero washed-out gamma or flat highlights.

The goal is to let a user who is already screening shoots in `rawselect`'s Darkroom Web UI select standout frames, tune a minimal set of HDR parameters interactively with **true WYSIWYG HDR preview in the browser**, save non-destructive recipes in PostgreSQL, and export full-resolution **Ultra HDR JPEG (Gain Map)** (and optionally 10-bit Rec.2020 PQ AVIF) — **never modifying source RAW/DNG files or `.lrcat`**.

### Non-Goals
- Not a full Lightroom / Darktable replacement (no local masks, healing brush, lens profile distortion editing, or AI denoising).
- Never writes back to `/media/dslr` source RAWs, never creates XMP sidecars beside DNGs, and never imports `torch` into `rawselect-server` or `rawselect-worker`.

---

## 2. Imaging & Color Pipeline

### 2.1 Linear RAW Decode (`rawpy`)

Decode straight from the preferred pixel file (ARW over DNG when paired, matching §5.1):

- **Interactive preview**: `half_size=True`, `output_bps=16`, `gamma=(1, 1)`, `no_auto_bright=True`, `use_camera_wb=True`, `output_color=rawpy.ColorSpace.Rec2020`, `highlight_mode=rawpy.HighlightMode.Blend` → downsample once to `<= 1600 px` float32 working buffer.
- **Full-resolution export**: same flags with `half_size=False` (full 42 MP linear float32).
- **Zero-EV exposure anchor**: because `no_auto_bright=True` returns unnormalized sensor linear values, auto-compute a deterministic per-photo base gain on decode (anchored either to median luminance -> 0.18 middle grey or matched to the photo's stored embedded-preview `mean_prev`) so `exposure_ev = 0.0` starts at a natural brightness.

### 2.2 Minimal Parameter Set (Non-Destructive Recipe)

Stored as JSON per photo; all math operates in linear light / perceptual chroma space:

| Parameter | Range | Default | Role |
|---|---:|---:|---|
| `exposure_ev` | `-3.0 .. +3.0` | `0.0` | Linear exposure multiplier (`2**ev`) |
| `hdr_headroom_ev` | `+0.5 .. +4.0` | `+2.0` | Peak HDR white above SDR white (`2**headroom`, e.g. `4.0×` at `+2 EV`) |
| `highlights` | `-1.0 .. +1.0` | `0.0` | Smooth highlight roll-off / recovery above `0.5` linear |
| `shadows` | `-1.0 .. +1.0` | `0.0` | Shadow toe lift while preserving black point |
| `contrast` | `-0.5 .. +0.5` | `0.0` | Filmic S-curve pivoted around `0.18` middle grey |
| `saturation` | `-0.5 .. +0.5` | `0.0` | Perceptual chroma scale (OKLab / ICtCp to avoid sky/skin hue shifts) |
| `wb_temp` / `wb_tint` | `-1.0 .. +1.0` | `0.0` | Subtle white-balance nudge relative to camera WB |

Built-in presets for one-click starting points:
- **Natural HDR** (`hdr_headroom_ev=1.6`, gentle highlight roll-off — portraits & daylight)
- **Vivid Daylight** (`hdr_headroom_ev=2.4`, slight shadow lift — landscapes & clouds)
- **Night Neon** (`hdr_headroom_ev=3.0`, controlled blacks — cityscapes & backlit lamps)

### 2.3 Dual-Rendition Tone Mapping & ISO 21496-1 Gain Map Encoding

From the same adjusted linear float32 buffer (converted cleanly to **Display P3** linear, which maximizes cross-device accuracy across Apple/Android/Windows/Chrome):

1. **HDR Rendition (`H`)**: soft-roll highlights smoothly into `[0, 2**hdr_headroom_ev]` so bright sources stay colorful rather than hard-clipping to channel-clipped magenta/yellow.
2. **SDR Base Rendition (`S`)**: AgX / filmic tone curve mapping `[0, 2**hdr_headroom_ev]` into `[0, 1]` with natural midtone contrast, encoded to Display P3 8-bit JPEG (ICC Display P3 embedded).
3. **Gain Map (`G`)**: computed from `(H, S)` per ISO 21496-1 (`log2((H + k_hdr) / (S + k_sdr))`, 8-bit grayscale at 1/2 or 1/4 resolution) and muxed via **Google `libultrahdr`** (`ultrahdr_app` or Python binding, ~2 MB static/shared build added to `backend/Dockerfile.cpu`).
4. **Optional Archival Format**: 10-bit `Rec.2020 PQ` `.avif` (via `libavif` / `pillow-avif-plugin` or `ffmpeg`) for users who prefer pure 10-bit HDR without JPEG 8-bit base.

---

## 3. System Architecture & Container Integration

### 3.1 Why Interactive Preview Runs in `rawselect-server` and Full Export in `rawselect-worker`

| Operation | Where it runs | Latency target | Memory budget |
|---|---|---|---|
| **Slider preview (`<= 1600 px`)** | `rawselect-server` | First open: ~0.5–0.9 s (half decode); each slider move: **< 80 ms** | Bounded LRU cache of **2–3 linear float32 buffers** (`~20–30 MB` each → `< 100 MB` RAM) |
| **Single-photo download (`42 MP`)** | `rawselect-server` (or delegated job) | ~2–4 s | ~500 MB peak (serialized via semaphore = 1) |
| **Batch export (`N` photos, `42 MP`)** | `rawselect-worker` via Valkey (`job_type="hdr_export"`) | ~2–3 s/photo | Cap concurrency to `1–2` full-res exports to stay safe on 8–16 GB NAS boxes |

### 3.2 Storage & Safety Guardrails

- **Database migration `0004_hdr_recipes.sql`**:
  ```sql
  CREATE TABLE hdr_recipes (
      photo_id            BIGINT PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
      preset              TEXT,
      params              JSONB NOT NULL,
      updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
      last_exported_at    TIMESTAMPTZ,
      last_export_relpath TEXT
  );
  ```
- **Export destination**:
  - **Zero-config mode**: direct browser download (`GET /api/v1/photos/{id}/hdr/download?format=ultrahdr_jpg|avif_pq`) — requires no extra Docker volume!
  - **Optional NAS export folder**: optional `RAWSELECT_HDR_EXPORT_DIR` (mounted at `/exports`, completely separate from `/media/dslr` and `_trash`) for batch exporting directly into a watched Immich / Google Drive sync folder.
- **Read-only RAW guarantee**: `rawselect-server` reads `/media/dslr` strictly read-only for HDR decoding (its existing write permission remains scoped exclusively to atomic `_trash` moves).

### 3.3 REST API Additions

- `GET /api/v1/photos/{id}/hdr/recipe` — return saved recipe (or default recipe + auto-anchor metadata).
- `PUT /api/v1/photos/{id}/hdr/recipe` — save/update non-destructive HDR recipe in PostgreSQL.
- `DELETE /api/v1/photos/{id}/hdr/recipe` — reset / remove saved recipe.
- `POST /api/v1/photos/{id}/hdr/preview` — accepts recipe JSON, returns `image/jpeg` (ISO 21496-1 Ultra HDR Gain Map JPEG, `<= 1600 px`, `Cache-Control: no-store`).
- `GET /api/v1/photos/{id}/hdr/download` — renders full-resolution Ultra HDR JPEG (or PQ AVIF) using saved recipe and streams as attachment with EXIF copied cleanly (camera/lens/date/GPS preserved via `exiftool` or `piexif`).
- `POST /api/v1/jobs` (`job_type="hdr_export"`, `photo_ids=[...]`, `format="ultrahdr_jpg"`) — async batch export to `RAWSELECT_HDR_EXPORT_DIR` with existing SSE progress reporting.

---

## 4. Darkroom Web UI Design ("HDR Studio")

Consistent with `web/src/styles/darkroom.css` (achromatic neutral charcoal `#111111`–`#1c1c1c`, zero blue/purple tint so color/highlight perception stays accurate):

1. **Entry point**: Press **`H`** in Loupe view (`LoupeView.tsx`) or click an `HDR` toggle button in the top bar / inspector to open the **HDR Studio** side panel.
2. **True Browser HDR Rendering**:
   - Display the server-rendered Gain Map JPEG directly inside a standard `<img>` element — Chrome / Edge / Safari on HDR screens automatically light up the HDR headroom natively!
   - Show a subtle hardware indicator badge using `window.matchMedia('(dynamic-range: high)').matches`:
     - `HDR 屏已激活` (active HDR output) vs `当前为 SDR 显示（预览 SDR 回退，导出仍含 Gain Map）`.
3. **Inspection Aids**:
   - **SDR / HDR Split Compare (`\`)**: render the exact same Gain Map JPEG on both halves of a draggable split divider, applying CSS `dynamic-range-limit: standard` to the SDR side so you can compare SDR fallback vs HDR highlights live on an HDR display.
   - **Headroom Zone Overlay (optional toggle)**: Canvas 2D overlay (same pattern as `PeakingImage`) coloring `+0..+1 EV` (amber), `+1..+2 EV` (orange), `+2..+4 EV` (red) regions — equivalent to Lightroom's *Visualize HDR*.
   - **Dual Histogram**: SDR `[0..1]` range + extended HDR `[+1..+4 EV]` tail on the right.
4. **Responsiveness**:
   - Slider changes debounce at `~100–120 ms` with `AbortController` cancelling any in-flight preview request so dragging feels snappy without piling up server work.

---

## 5. Phased Implementation Plan

### Phase M4-A — Core HDR Engine & CLI Validation (First Milestone)
- Implement `backend/src/rawselect/imaging/hdr.py`:
  - 16-bit linear `rawpy` decode + auto-exposure anchor
  - Dual-rendition tone mapping (HDR Display P3 linear + AgX/filmic SDR base)
  - `libultrahdr` Gain Map JPEG writer + metadata copy
  - Unit tests with synthetic 16-bit linear HDR ramps verifying Gain Map metadata presence, SDR/HDR monotonicity, and zero NaN/clipping artifacts.
- Add CLI command `rawselect hdr-render <input_raw> -o <output.jpg> [--headroom 2.0 ...]`
- **Done (as built)**: no `libultrahdr` — the container is muxed in Python: primary = [EXIF] + Display P3 ICC (v2.1, sRGB TRC) + ISO 21496-1 version marker + `hdrgm`/`Container:Directory` XMP + CIPA MPF; gain map = `hdrgm` XMP + ISO 21496-1 metadata, one luminance channel at 1/2 resolution. Capture EXIF/GPS is copied from the RAW's TIFF header with Pillow *before* the MPF offsets are fixed, so no ExifTool pass can strip the gain map. Tests: `backend/tests/test_hdr_engine.py`. Measured on one A7R3 ARW (Windows dev box): 1600 px render ≈ 0.13 s after a 0.3 s half decode; full 7968×5320 ≈ 1.2 s decode + 3.1 s render, 11 MB.
- **Gate before M4-B**: Render 5–10 real Sony A7R3 `.ARW` and Lightroom `.DNG` files (sunlit sky, backlit portrait, night street) and visually inspect on Windows HDR monitor + iPhone + Immich to tune default tone curve and highlight roll-off.

### Phase M4-B — Recipes DB, Fast Preview Endpoint & Export Job
- Add `backend/src/rawselect/db/migrations/0004_hdr_recipes.sql` + store/repo methods.
- Add bounded in-memory linear LRU cache and preview/recipe/download endpoints in `server/app.py`.
- Add `hdr_export` job type in `worker/runner.py` and package `libultrahdr` into `backend/Dockerfile.cpu`.
- Add backend unit & API integration tests.

### Phase M4-C — Darkroom Web UI "HDR Studio"
- Add `web/src/components/HdrStudioPanel.tsx` + split compare & headroom overlay in `LoupeView.tsx`.
- Wire `H` hotkey, debounced `AbortController` preview fetch, recipe save/reset, and single/batch export trigger.
- Add Vitest component tests and verify `pnpm run build`.

### Phase M4-D — Smart Discovery & AEB Protection (Optional Polish)
- Add Grid filter chip for **High-Dynamic-Range Candidates** using existing `quality_metrics` (`clip_hi_prev` + `clip_lo_prev` spread).
- Add **AEB Bracket Protection** in `stages/cull_engine.py`: detect consecutive frames within a short time window that share framing (high DINOv2 cosine) but step in `exposure_bias` (`0 / -2 / +2 EV`), tag as `aeb_bracket`, and suppress auto-delete suggestions.

---

## 6. Key Risks & Mitigations

| Risk | Mitigation |
|---|---|
| **Bayer ARW vs Lightroom Linear DNG differences** | `rawpy` behaves slightly differently on demosaiced linear DNGs (already handled for half-size in `raw_decoder.py`). Test both `.ARW` and `.DNG` explicitly in M4-A before building UI. |
| **Highlight color shifts (magenta clipping / glowing skin)** | Use `HighlightMode.Blend`, perform chroma adjustments in OKLab/ICtCp, and gently desaturate near sensor clip ceiling (AgX-style inset matrix). |
| **42 MP float32 RAM spikes (~500 MB/frame)** | Keep interactive previews at `<= 1600 px` (~25 MB); cap full-res concurrent exports to `1` on `< 16 GiB` RAM and `2` on `>= 32 GiB` RAM via `WorkerHardwareProfile`. |
| **Docker image bloat & cross-platform builds** | `libultrahdr` (`ultrahdr_app`) is small C++ with minimal deps (~2 MB binary); build cleanly in a multi-stage stage inside `backend/Dockerfile.cpu` and keep a pure-Python fallback error message when unavailable on dev boxes. |
| **EXIF & orientation drift** | Apply LibRaw orientation (`use_camera_wb`, upright output), write `Orientation=1` in exported JPEG, and copy capture EXIF/GPS tags cleanly so Immich/Lightroom/Apple Photos timeline sorting stays intact. |
