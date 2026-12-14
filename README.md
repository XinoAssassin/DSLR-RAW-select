# DSLR-RAW-select (`rawselect`)

AI-assisted DSLR RAW screening, focus inspection, and asset management system designed to run on a NAS with GPU acceleration.

> Built to catch **misfocused eyes/subjects over sharp bokeh**, **shutter-speed motion blur**, **closed eyes**, and **near-duplicate burst frames** across Sony ARW, Nikon NEF, Canon CR2/CR3, Fujifilm RAF, Panasonic RW2, and Lightroom/camera DNG libraries — without ever writing back to your RAW files or `.lrcat` catalog.

---

## Key Capabilities

- **3-Track Pixel Architecture** ([`docs/architecture.md`](docs/architecture.md)):
  - **Display Track**: Upright previews in original Adobe RGB (1998) or sRGB with lossless ICC profile preservation (`<= 2048 px`); tiny Lightroom DNG previews automatically upgraded from LibRaw half-res decode.
  - **Model & Exposure Track**: `>= 640 px` embedded previews (so auto-brightened RAW decodes never fake exposure comparisons).
  - **Diagnostic Track**: Sequential-read `rawpy` `half_size` decode feeding `768×768` 1:1 subject/eye crops centered by **camera AF focus point (`FocusLocation` / `AFArea`) -> verified YuNet face -> focus-weighted DINOv2 saliency peak**.
- **GPU Screening & Search (`rawselect-ml`)**:
  - **DINOv2-S (`vit_small_patch14_dinov2.lvd142m`)** + **SigLIP 2 (`google/siglip2-base-patch16-384`)** co-resident in ~850 MiB VRAM for instant burst clustering, scene routing (`portrait` / `documentary` / `landscape`), and **bilingual Chinese / English natural-language search** (`< 50 ms`).
  - **TOPIQ-NR + ARNIQA + LIQE-mix** strictly on `768×768` 1:1 subject crops + 2D FFT directional anisotropy for motion blur vs. bokeh separation.
- **Darkroom Light Table Web UI (`web/`)**:
  - Neutral charcoal achromatic interface (Capture One / Leica style, zero color cast), virtualized Grid (`G`), ICC-managed Loupe (`L`), 2-up / 4-up synchronized 1:1 Eye Compare (`C`), real-time Canvas 2D Focus Peaking (`E`), and Lightroom keyboard shortcuts (`P`/`X`/`U`/`0–5`/`Z`/`K`/`/`).
- **Non-Destructive Dual-Track Cleanup**:
  - Un-cataloged shoots: atomic `os.replace` soft-move into `<media_root>/_trash/` with instant undo/restore (zero `unlink`/`rmtree`).
  - Lightroom-cataloged shoots: pull queued rejects (`X`) into Lightroom Classic via [`lrplugin/RawSelectBridge.lrplugin`](lrplugin/RawSelectBridge.lrplugin/README.md).

---

## Deployment Options

### 1. TrueNAS SCALE Custom App ("Install via YAML", Prebuilt GHCR Images)

GitHub Actions (`.github/workflows/docker.yml`) builds and publishes two multi-stage images to `ghcr.io`:
- `ghcr.io/xinoassassin/rawselect-cpu:latest` — FastAPI server + bundled Darkroom Web SPA + CPU worker (`ExifTool`, `rawpy`, `OpenCV`, `MediaPipe`)
- `ghcr.io/xinoassassin/rawselect-ml:latest` — Stateless CUDA 12.8 PyTorch inference service

See [`deploy/truenas/README.md`](deploy/truenas/README.md) for dataset setup and deploying the prebuilt GHCR images via **TrueNAS Apps → Discover Apps → Install via YAML** (PostgreSQL migrations apply automatically at startup).

### 2. Source Build via Docker Compose

```bash
cd deploy/truenas
cp .env.example .env    # set POSTGRES_PASSWORD and dataset host paths
docker compose build
docker compose up -d
```

---

## Repository Layout

| Path | Description |
|---|---|
| [`backend/`](backend/) | Core engine (`rawselect` Python 3.12 package, FastAPI server, worker, ML service, 417+ pytest suite) |
| [`web/`](web/) | React 19 + TypeScript + Vite + Tailwind v4 Darkroom Web SPA |
| [`deploy/truenas/`](deploy/truenas/README.md) | 5-container TrueNAS SCALE compose (`docker-compose.yml` + `.env.example` + ZFS guide) |
| [`lrplugin/`](lrplugin/RawSelectBridge.lrplugin/README.md) | Optional Lightroom Classic Lua 5.1 reject-flag sync plugin |
| [`docs/`](docs/architecture.md) | Master architecture ([`architecture.md`](docs/architecture.md)) & empirical M1 benchmarks ([`benchmarks.md`](docs/benchmarks.md)) |
| [`tools/`](tools/README.md) | Legacy standalone workstation scripts (retained read-only for reference; see [`HANDOVER.md`](HANDOVER.md)) |

---

## Local Development

```bash
# Backend tests & lint
cd backend
uv sync --group dev --extra ml
uv run --no-sync ruff check --config pyproject.toml . ../benchmarks
uv run --no-sync pytest tests -q

# Web Darkroom UI
cd web
pnpm install --frozen-lockfile
pnpm run dev        # proxies /api to http://127.0.0.1:8780
pnpm run test
pnpm run build
```
