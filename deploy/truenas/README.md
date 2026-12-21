# rawselect on TrueNAS SCALE

Five-container Immich-style deployment ([`docs/architecture.md`](../../docs/architecture.md) §3–§4):

| Service | Image | GPU | Photo library `/media/dslr` | Host port |
|---|---|---|---|---|
| `rawselect-postgres` | `pgvector/pgvector:pg19` | – | – | – |
| `rawselect-valkey` | `valkey/valkey:8-alpine` | – | – | – |
| `rawselect-server` | `ghcr.io/<owner>/rawselect-cpu` / `backend/Dockerfile.cpu` | – | read-write, `_trash` moves only | `SERVER_PORT` (8780) |
| `rawselect-worker` | `ghcr.io/<owner>/rawselect-cpu` / `backend/Dockerfile.cpu` | – | **read-only** | – |
| `rawselect-ml` | `ghcr.io/<owner>/rawselect-ml` / `backend/Dockerfile.ml` | NVIDIA (e.g. RTX 3060 Ti 8 GB) | **not mounted** | `ML_PORT` (8001) |

## 1. Create the datasets

Run once in the TrueNAS shell as root (example uses pool `highspeed/appConfig/rawselect`).
The parent dataset sets `compression=zstd` and `atime=off` for all five children; each child gets
the `recordsize` that matches its I/O.

```bash
zfs create -o compression=zstd -o atime=off highspeed/appConfig/rawselect
zfs create -o recordsize=16K  -o com.sun:auto-snapshot=true  highspeed/appConfig/rawselect/pgdata
zfs create -o recordsize=16K  -o com.sun:auto-snapshot=false highspeed/appConfig/rawselect/valkey
zfs create -o recordsize=32K  -o com.sun:auto-snapshot=false highspeed/appConfig/rawselect/thumbs
zfs create -o recordsize=128K -o com.sun:auto-snapshot=false highspeed/appConfig/rawselect/previews
zfs create -o recordsize=1M   -o com.sun:auto-snapshot=false highspeed/appConfig/rawselect/models
```

| Dataset | `recordsize` | Container path | Snapshots |
|---|---|---|---|
| `pgdata` | 16K (PostgreSQL 19 + pgvector on NVMe/zstd) | `/var/lib/postgresql` | **on** — the only non-rebuildable state |
| `valkey` | 16K | `/data` | off |
| `thumbs` | 32K (15–30 KB grid thumbnails) | `/cache/thumbs` | off — rebuildable cache |
| `previews` | 128K (~120–350 KB previews / 1:1 crops) | `/cache/previews` | off — rebuildable cache |
| `models` | 1M (model weights) | `/cache/models` | off — re-downloadable |

TrueNAS takes snapshots through **Data Protection → Periodic Snapshot Tasks**, not the
`com.sun:auto-snapshot` property; add a task for `highspeed/appConfig/rawselect/pgdata` (non-recursive),
e.g. hourly with 2-day retention. The property only documents intent for other tools.

Check:

```bash
zfs get -r recordsize,compression,atime,com.sun:auto-snapshot highspeed/appConfig/rawselect
```

(Optional) For face & blink diagnostics, place `yunet.onnx` and `face_landmarker.task` in
`highspeed/appConfig/rawselect/models/`. Note that `rawselect-server` and `rawselect-worker`
automatically run any pending SQL migrations at startup, protected by a PostgreSQL advisory lock.

## 2a. Option A — Install via TrueNAS Custom App YAML (prebuilt GHCR images, zero build)

GitHub Actions publishes prebuilt images to GHCR (`ghcr.io/<owner>/rawselect-cpu:latest` and
`ghcr.io/<owner>/rawselect-ml:latest`). To deploy through **TrueNAS Apps → Discover Apps →
Install via YAML**, adapt [`docker-compose.yml`](docker-compose.yml) into a local standalone YAML
(remove `build:`, `env_file:`, `name:`, `container_name:`, replace `${VAR}` placeholders with your
actual host paths and `POSTGRES_PASSWORD`, and point `rawselect-server`/`rawselect-worker` to
`ghcr.io/<owner>/rawselect-cpu:latest` and `rawselect-ml` to
`ghcr.io/<owner>/rawselect-ml:latest`). Keep that host-specific YAML local (`deploy/truenas/custom-app.yml`
is gitignored).

1. Make sure NVIDIA drivers are enabled in **Apps → Configuration → Settings**.
2. Paste your standalone YAML into **Install via YAML**, ensuring `POSTGRES_PASSWORD` matches both
   `RAWSELECT_DB_URL` lines (letters, digits, `-` and `_` only).
3. Click **Install**. Open `http://<truenas-ip>:8780` once all five services turn healthy.

## 2b. Option B — Build from source with Docker Compose (SSH)

```bash
cd /mnt/<pool>/<path-to-checkout>/deploy/truenas
cp .env.example .env
vi .env          # at least POSTGRES_PASSWORD; check DSLR_HOST_PATH and HIGHSPEED_ROOT
```

`POSTGRES_PASSWORD` is embedded in a connection URL: letters, digits, `-` and `_` only.

## 3. Build and start (Option B)

Build and run from the shell (`default-runtime: nvidia` is enabled when TrueNAS NVIDIA drivers
are installed):

```bash
docker compose build
# If archive.ubuntu.com drops connections on your network when building rawselect-ml:
# docker compose build --build-arg UBUNTU_MIRROR=mirrors.aliyun.com rawselect-ml
docker compose up -d
docker compose ps          # all five should become "healthy"
docker compose logs -f rawselect-worker
```

Start order is enforced by health checks: postgres + valkey → ml → worker; server needs only
postgres + valkey. The ml health check allows 120 s for the first start. Both `rawselect-server`
and `rawselect-worker` apply pending database migrations on startup automatically (you can also
run `docker compose run --rm --no-deps rawselect-server uv run --no-sync rawselect db migrate`
explicitly if you prefer).

The server / worker image builds from the repo root (`build.context: ../..`): a
`node:22-alpine` stage runs `pnpm run build` on `web/` and the runtime stage copies
`web/dist` to `/app/web/dist` (`RAWSELECT_WEB_DIST_DIR`). The repo-root `.dockerignore` keeps
the venv, `node_modules`, `tools/`, `experiments/` and photos out of the build context. The ml
image still builds from `backend/` alone.

Smoke checks:

```bash
curl -fsS http://localhost:8780/api/v1/health
curl -fsS http://localhost:8001/health
docker exec rawselect-ml nvidia-smi
docker exec rawselect-worker touch /media/dslr/.rw-test   # must FAIL: read-only file system
```

Web UI: `http://<truenas-ip>:8780` (the Darkroom SPA); the zero-JS M0 control page stays at
`http://<truenas-ip>:8780/control`.

Update after `git pull`:

```bash
docker compose build && docker compose up -d
```

## 4. Backup

Snapshots of `pgdata` are crash-consistent; take a logical dump as well, to the `data` pool:

```bash
mkdir -p /mnt/data/backup/rawselect
docker exec rawselect-postgres pg_dump -U rawselect -d rawselect -Fc \
  > /mnt/data/backup/rawselect/rawselect-$(date +%F).dump
```

(`docker exec` without `-t`, so no TTY mangles the binary dump.) Schedule it under
**System → Advanced → Cron Jobs**. Restore into an empty database:

```bash
docker exec -i rawselect-postgres pg_restore -U rawselect -d rawselect --clean --if-exists \
  < /mnt/data/backup/rawselect/rawselect-YYYY-MM-DD.dump
```

`thumbs`, `previews` and `models` are caches and are not backed up.

## 5. Remote ML node (Windows RTX 5080 PC, optional)

For a large batch, `rawselect-ml` can run on the Windows workstation (RTX 5080 16 GB, `sm_120`)
over 10 GbE. The image is the same: it uses the cu128 torch build, which supports `sm_120`.
The ml service is stateless; it only needs the previews cache (read-only) and a local model
cache.

1. **Share the previews dataset.** In TrueNAS create an SMB share for
   `/mnt/highspeed/appConfig/rawselect/previews` (e.g. name `rawselect-previews`) with a user that has
   read-only access.
2. **On the PC** (Docker Desktop, WSL 2 backend, current NVIDIA driver), from a checkout of
   this repo:

   ```powershell
   docker build -f backend/Dockerfile.ml -t rawselect-ml:local backend
   docker volume create --driver local `
     --opt type=cifs `
     --opt device=//<truenas-ip>/rawselect-previews `
     --opt o=username=<user>,password=<pass>,vers=3.0,ro `
     rawselect-previews
   docker run -d --name rawselect-ml --gpus all -p 8001:8001 `
     -e RAWSELECT_GPU_MEMORY_FRACTION=0.80 `
     -v rawselect-previews:/cache/previews:ro `
     -v rawselect-models:/cache/models `
     rawselect-ml:local
   curl.exe -fsS http://localhost:8001/health
   ```

   The ml port has no authentication: allow inbound 8001 in Windows Firewall from
   `<truenas-ip>` only.
3. **On the NAS**, point the worker at the PC and recreate it:

   ```bash
   echo 'ML_SERVICE_URL=http://<pc-ip>:8001' >> .env
   docker compose up -d rawselect-worker rawselect-server
   ```

4. **Switch back** by removing `ML_SERVICE_URL` from `.env` and running the same
   `docker compose up -d` command. The local `rawselect-ml` keeps running throughout (the
   worker's `depends_on` waits for it), it just receives no requests.

Scores from the two GPUs should agree, but nvJPEG and the CPU decode path drift slightly
(`HANDOVER.md` §8.12): the `backend` column on `embeddings` records which path produced a
vector, and the two must not be mixed within one comparison.
