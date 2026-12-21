"""Structure checks for deploy/truenas/docker-compose.yml and the two backend Dockerfiles
(docs/architecture.md §3, §4). Pure file parsing: no Docker needed."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")  # PyYAML, pulled in by uvicorn[standard]

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
DEPLOY = REPO / "deploy" / "truenas"
COMPOSE = DEPLOY / "docker-compose.yml"

SERVICES = {
    "rawselect-postgres",
    "rawselect-valkey",
    "rawselect-server",
    "rawselect-worker",
    "rawselect-ml",
}
DATASETS = {
    "pgdata": "/var/lib/postgresql",
    "valkey": "/data",
    "thumbs": "/cache/thumbs",
    "previews": "/cache/previews",
    "models": "/cache/models",
}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(_read(COMPOSE))


@pytest.fixture(scope="module")
def services(compose: dict) -> dict:
    return compose["services"]


def _volumes(svc: dict) -> list[str]:
    return [v for v in svc.get("volumes", []) if isinstance(v, str)]


def _env(svc: dict) -> dict:
    env = svc.get("environment", {})
    if isinstance(env, list):
        env = dict(item.split("=", 1) for item in env)
    return env


def _target(volume: str) -> tuple[str, str]:
    """'${X}/thumbs:/cache/thumbs:ro' -> ('/cache/thumbs', 'ro'); mode '' when absent."""
    parts = volume.split(":")
    if parts[-1] in ("ro", "rw"):
        return parts[-2], parts[-1]
    return parts[-1], ""


def test_exactly_five_services(services: dict) -> None:
    assert set(services) == SERVICES


def test_postgres(services: dict) -> None:
    pg = services["rawselect-postgres"]
    assert pg["image"] == "pgvector/pgvector:pg19"
    assert pg["mem_limit"] == "2g"
    assert pg["shm_size"] == "256m"
    cmd = " ".join(pg["command"])
    for setting in ("shared_buffers=256MB", "effective_cache_size=1536MB",
                    "maintenance_work_mem=256MB", "work_mem=16MB", "max_connections=32"):
        assert setting in cmd
    assert "pg_isready" in " ".join(pg["healthcheck"]["test"])


def test_valkey(services: dict) -> None:
    vk = services["rawselect-valkey"]
    assert vk["image"] == "valkey/valkey:8-alpine"
    assert vk["command"] == ["valkey-server", "--appendonly", "yes"]
    assert vk["mem_limit"] == "256m"
    assert "valkey-cli" in vk["healthcheck"]["test"]


def test_all_highspeed_datasets_wired(services: dict) -> None:
    wired: dict[str, str] = {}
    for svc in services.values():
        for v in _volumes(svc):
            m = re.match(r"\$\{HIGHSPEED_ROOT\}/(\w+):", v)
            if m:
                wired.setdefault(m.group(1), _target(v)[0])
    assert wired == DATASETS


def test_worker_mounts_library_read_only(services: dict) -> None:
    worker = services["rawselect-worker"]
    dslr = [v for v in _volumes(worker) if _target(v)[0] == "/media/dslr"]
    assert dslr == ["${DSLR_HOST_PATH}:/media/dslr:ro"]
    models = [v for v in _volumes(worker) if _target(v)[0] == "/cache/models"]
    assert models == ["${HIGHSPEED_ROOT}/models:/cache/models:ro"]
    assert worker["command"] == ["uv", "run", "--no-sync", "rawselect", "worker"]
    assert "rawselect-ml:8001" in _env(worker)["RAWSELECT_ML_SERVICE_URL"]
    assert set(worker["depends_on"]) == {"rawselect-postgres", "rawselect-valkey", "rawselect-ml"}
    assert all(d["condition"] == "service_healthy" for d in worker["depends_on"].values())


def test_server_mounts(services: dict) -> None:
    server = services["rawselect-server"]
    targets = dict(_target(v) for v in _volumes(server))
    assert targets["/cache/thumbs"] == "ro"
    assert targets["/cache/previews"] == "ro"
    assert "/media/dslr" in targets  # rw only for the controlled _trash os.replace
    assert any(p.endswith(":8780") for p in server["ports"])
    assert "/api/v1/health" in " ".join(server["healthcheck"]["test"])
    assert set(server["depends_on"]) == {"rawselect-postgres", "rawselect-valkey"}


def test_ml_isolated_from_library_and_db(services: dict) -> None:
    ml = services["rawselect-ml"]
    targets = dict(_target(v) for v in _volumes(ml))
    assert "/media/dslr" not in targets
    assert not any("DSLR_HOST_PATH" in v for v in _volumes(ml))
    assert targets == {"/cache/models": "", "/cache/previews": "ro"}
    env = _env(ml)
    assert "RAWSELECT_DB_URL" not in env
    assert not any("POSTGRES" in str(k) or "POSTGRES" in str(v) for k, v in env.items())
    assert "env_file" not in ml
    assert any(p.endswith(":8001") for p in ml["ports"])
    assert "/health" in " ".join(ml["healthcheck"]["test"])


def test_gpu_only_on_ml(services: dict) -> None:
    ml = services["rawselect-ml"]
    assert ml["runtime"] == "nvidia"
    devices = ml["deploy"]["resources"]["reservations"]["devices"]
    assert any(d["driver"] == "nvidia" and "gpu" in d["capabilities"] for d in devices)
    for name in SERVICES - {"rawselect-ml"}:
        assert "runtime" not in services[name]
        assert "deploy" not in services[name]


def test_builds_point_at_backend(services: dict) -> None:
    """server and worker build from the repo root (the CPU image also builds web/); ml builds
    from backend/ alone."""
    expected = {
        "rawselect-server": (REPO, "backend/Dockerfile.cpu"),
        "rawselect-worker": (REPO, "backend/Dockerfile.cpu"),
        "rawselect-ml": (BACKEND, "Dockerfile.ml"),
    }
    for name, (context, dockerfile) in expected.items():
        build = services[name]["build"]
        assert build["dockerfile"] == dockerfile
        assert (DEPLOY / build["context"]).resolve() == context
        assert (context / dockerfile).is_file()


def test_dockerfile_cpu() -> None:
    text = _read(BACKEND / "Dockerfile.cpu")
    assert re.search(r"^FROM node:22-alpine AS web-builder\s*$", text, re.M)
    assert "pnpm install --frozen-lockfile" in text
    assert "pnpm run build" in text
    assert re.search(r"^FROM python:3\.12-slim-bookworm\s*$", text, re.M)
    assert "COPY --from=web-builder /web/dist /app/web/dist" in text
    assert "RAWSELECT_WEB_DIST_DIR=/app/web/dist" in text
    assert "MALLOC_ARENA_MAX=2" in text
    assert "COPY backend/pyproject.toml backend/uv.lock ./" in text
    assert "COPY backend/src/ ./src/" in text
    assert "libimage-exiftool-perl" in text
    assert "ghcr.io/astral-sh/uv" in text
    assert re.search(r"^EXPOSE 8780\s*$", text, re.M)
    assert '"rawselect", "serve"' in text
    for pkg in ("torch", "torchvision", "triton"):
        assert f"--no-install-package {pkg} " in text


def test_dockerignore_keeps_repo_root_context_small() -> None:
    path = REPO / ".dockerignore"
    assert path.is_file()
    lines = [line.strip() for line in _read(path).splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    patterns = {line.rstrip("/") for line in lines}
    for pattern in ("web/node_modules", "web/dist", "backend/.venv", "backend/tests", ".git",
                    "Scripts", "Lib", "tools", "experiments"):
        assert pattern in patterns, pattern
    # what the build needs must not be ignored
    for needed in ("web", "web/src", "backend", "backend/src", "backend/uv.lock"):
        assert needed not in patterns, needed
    assert "!web/public/**" in lines
    assert lines.index("!web/public/**") > lines.index("**/*.PNG")


def test_dockerfile_cpu_excludes_all_torch_cuda_wheels() -> None:
    """Every package torch pulls in on Linux only (CUDA wheels) is skipped, so a torch bump in
    uv.lock cannot silently put CUDA back into the server/worker image."""
    lock = tomllib.loads(_read(BACKEND / "uv.lock"))
    pkgs = {p["name"]: p for p in lock["package"]}
    todo, linux_only = ["torch", "torchvision"], set()
    while todo:
        name = todo.pop()
        if name in linux_only:
            continue
        linux_only.add(name)
        for dep in pkgs[name].get("dependencies", []):
            marker = dep.get("marker", "")
            cuda = re.match(r"(nvidia|cuda|triton)", dep["name"])
            if "sys_platform != 'win32'" in marker or cuda or dep["name"] in linux_only:
                todo.append(dep["name"])
    excluded = set(re.findall(r"--no-install-package (\S+)", _read(BACKEND / "Dockerfile.cpu")))
    assert linux_only <= excluded, sorted(linux_only - excluded)


def test_dockerfile_ml() -> None:
    text = _read(BACKEND / "Dockerfile.ml")
    assert re.search(r"^FROM nvidia/cuda:12\.8\.0-runtime-ubuntu24\.04\s*$", text, re.M)
    assert "uv sync --frozen --no-dev" in text
    assert "--no-install-package torch" not in text
    for env in ("MALLOC_ARENA_MAX=2",
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                "HF_HOME=/cache/models/hf", "TORCH_HOME=/cache/models/torch"):
        assert env in text
    assert re.search(r"^EXPOSE 8001\s*$", text, re.M)
    assert '"rawselect", "ml-serve"' in text


def test_env_example_covers_compose_variables() -> None:
    env_text = _read(DEPLOY / ".env.example")
    defined = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]*)=", env_text, re.M))
    used = set(re.findall(r"(?<!\$)\$\{([A-Z][A-Z0-9_]*)", _read(COMPOSE)))
    assert used <= defined, used - defined
    for key in ("POSTGRES_PASSWORD", "DSLR_HOST_PATH", "HIGHSPEED_ROOT", "SERVER_PORT",
                "ML_PORT", "RAW_DECODE_WORKERS", "EXIFTOOL_POOL_SIZE", "PREFETCH_QUEUE",
                "GPU_MEMORY_FRACTION", "ML_RESIDENCY_MODE"):
        assert key in defined


def test_hardware_tuning_defaults_to_auto(services: dict) -> None:
    """Worker concurrency and ML residency auto-tune unless the .env pins them."""
    worker, ml = _env(services["rawselect-worker"]), _env(services["rawselect-ml"])
    assert worker["RAWSELECT_RAW_DECODE_WORKERS"] == "${RAW_DECODE_WORKERS:-0}"
    assert worker["RAWSELECT_EXIFTOOL_POOL_SIZE"] == "${EXIFTOOL_POOL_SIZE:-0}"
    assert worker["RAWSELECT_PREFETCH_QUEUE"] == "${PREFETCH_QUEUE:-0}"
    assert ml["RAWSELECT_ML_RESIDENCY_MODE"] == "${ML_RESIDENCY_MODE:-auto}"
    assert "RAWSELECT_ML_RESIDENCY_MODE" not in worker
    env = dict(re.findall(r"^([A-Z][A-Z0-9_]*)=(.*)$", _read(DEPLOY / ".env.example"), re.M))
    assert env["RAW_DECODE_WORKERS"] == env["EXIFTOOL_POOL_SIZE"] == env["PREFETCH_QUEUE"] == "0"
    assert env["ML_RESIDENCY_MODE"] == "auto"


def test_github_workflows_cover_ci_and_ghcr_builds() -> None:
    wf_dir = REPO / ".github" / "workflows"
    ci = yaml.safe_load(_read(wf_dir / "ci.yml"))
    docker_wf = yaml.safe_load(_read(wf_dir / "docker.yml"))
    assert set(ci["jobs"]) == {"backend", "web"}
    build_job = docker_wf["jobs"]["build"]
    assert build_job["permissions"]["packages"] == "write"
    includes = build_job["strategy"]["matrix"]["include"]
    by_name = {item["name"]: item for item in includes}
    assert set(by_name) == {"cpu", "ml"}
    assert by_name["cpu"]["dockerfile"] == "backend/Dockerfile.cpu"
    assert by_name["cpu"]["context"] == "."
    assert by_name["ml"]["dockerfile"] == "backend/Dockerfile.ml"
    assert by_name["ml"]["context"] == "backend"


def test_dockerfile_cpu_bundles_face_models_with_sha256() -> None:
    text = _read(BACKEND / "Dockerfile.cpu")
    yunet_sha = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    landmarker_sha = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    assert "/app/models/yunet.onnx" in text
    assert "/app/models/face_landmarker.task" in text
    assert yunet_sha in text
    assert landmarker_sha in text
    assert "sha256sum -c" in text
    assert text.index("/app/models/yunet.onnx") < text.index("COPY backend/pyproject.toml")


def test_find_model_file_prefers_models_dir_and_falls_back_to_bundled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    from rawselect.stages import face_and_classical

    models_dir = tmp_path / "cache_models"
    bundled_dir = tmp_path / "bundled_models"
    repo_tmp = tmp_path / "repo_tmp"
    sys_tmp = tmp_path / "sys_tmp"
    for d in (models_dir, bundled_dir, repo_tmp, sys_tmp):
        d.mkdir()

    monkeypatch.setattr(face_and_classical, "BUNDLED_MODELS_DIR", bundled_dir)
    monkeypatch.setattr(face_and_classical, "REPO_TMP", repo_tmp)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(sys_tmp))

    assert face_and_classical.find_model_file(("yunet.onnx",), models_dir=models_dir) is None

    bundled_file = bundled_dir / "yunet.onnx"
    bundled_file.write_bytes(b"bundled")
    assert (
        face_and_classical.find_model_file(("yunet.onnx",), models_dir=models_dir)
        == bundled_file
    )

    override_file = models_dir / "yunet.onnx"
    override_file.write_bytes(b"override")
    assert (
        face_and_classical.find_model_file(("yunet.onnx",), models_dir=models_dir)
        == override_file
    )


def test_worker_runner_logs_face_model_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import tempfile

    from rawselect.common.config import Settings
    from rawselect.queue import InMemoryJobBroker
    from rawselect.stages import face_and_classical
    from rawselect.worker import IngestAndCacheJobRunner, InMemoryM0Store

    models_dir = tmp_path / "cache_models"
    bundled_dir = tmp_path / "bundled_models"
    repo_tmp = tmp_path / "repo_tmp"
    sys_tmp = tmp_path / "sys_tmp"
    for d in (models_dir, bundled_dir, repo_tmp, sys_tmp):
        d.mkdir()

    monkeypatch.setattr(face_and_classical, "BUNDLED_MODELS_DIR", bundled_dir)
    monkeypatch.setattr(face_and_classical, "REPO_TMP", repo_tmp)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(sys_tmp))

    settings = Settings(media_root=tmp_path, models_dir=models_dir)

    with (
        caplog.at_level(logging.INFO, logger="rawselect.worker.runner"),
        IngestAndCacheJobRunner(settings, InMemoryM0Store(), InMemoryJobBroker()) as runner,
    ):
        (bundled_dir / "yunet.onnx").write_bytes(b"yunet")
        caplog.clear()
        yunet, landmarker = runner.log_face_model_status()
        assert yunet == bundled_dir / "yunet.onnx"
        assert landmarker is None
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "MISSING" in warnings[0].message

        (bundled_dir / "face_landmarker.task").write_bytes(b"landmarker")
        caplog.clear()
        yunet, landmarker = runner.log_face_model_status()
        assert yunet == bundled_dir / "yunet.onnx"
        assert landmarker == bundled_dir / "face_landmarker.task"
        infos = [r for r in caplog.records if r.levelno == logging.INFO]
        assert any("face diagnostics ready" in r.message for r in infos)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
