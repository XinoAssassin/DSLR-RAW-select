"""M4-B: HDR recipes in the store, the server's HDR endpoints and the worker's hdr_export job.

LibRaw is faked: rawselect.imaging.hdr.decode_linear_raw is replaced by a counting stub that
returns a synthetic linear Display P3 frame with highlights above SDR white, so everything after
the decode -- recipe, tone mapping, gain map, Ultra HDR container, EXIF best effort, files -- is
the real code. The store tests run against PostgreSQL as well when RAWSELECT_TEST_DB_URL points
at a scratch PostgreSQL + pgvector database."""
from __future__ import annotations

import os
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rawselect.common import FileKind, Settings
from rawselect.common.paths import resolve_media_file
from rawselect.db import discover_migrations
from rawselect.imaging import HDR_PRESETS, DecodedLinearRaw, HdrRecipe, RawCorruptError
from rawselect.imaging import hdr as hdr_engine
from rawselect.imaging.hdr import parse_ultrahdr_jpeg
from rawselect.ingest import LogicalPhotoGroup, ScannedFile
from rawselect.queue import InMemoryJobBroker, Job
from rawselect.server.app import _attachment, _LinearRawCache, create_server_app
from rawselect.worker import IngestAndCacheJobRunner, InMemoryM0Store, M0Store, PostgresM0Store

SHOOT = "2025-05-17"
REL_DIR = f"2025/{SHOOT}"
LIVE_DB_URL = os.environ.get("RAWSELECT_TEST_DB_URL")
MEAN_PREV = 118.0
RECIPE_KEYS = {"exposure_ev", "hdr_headroom_ev", "highlights", "shadows", "contrast",
               "saturation", "wb_temp", "wb_tint", "preset"}


# ---------------------------------------------------------------------------
# a fake LibRaw decode and synthetic photos
# ---------------------------------------------------------------------------

def _linear(w: int, h: int) -> DecodedLinearRaw:
    """A gradient up to 0.6 with a bright window at 6x SDR white: the gain map has range."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w * 0.6, yy / h * 0.6, (xx + yy) / (w + h) * 0.6], axis=-1)
    img[h // 4:h // 2, w // 2:3 * w // 4] = 6.0
    return DecodedLinearRaw(linear_p3=img.astype(np.float32), width=w, height=h,
                            base_gain=1.25, peak_linear=6.0, is_half=True)


class _FakeDecode:
    """Stands in for decode_linear_raw; records every call."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self.error = error

    def __call__(self, source, *, half_size=False, max_long_side=None, target_mean_srgb=None):
        self.calls.append({"source": source, "half_size": half_size,
                           "max_long_side": max_long_side, "target_mean_srgb": target_mean_srgb})
        if self.error is not None:
            raise self.error
        w, h = 480, 320
        if max_long_side and max_long_side < w:
            w, h = max_long_side, round(h * max_long_side / w)
        return _linear(w, h)


@pytest.fixture
def decode(monkeypatch) -> _FakeDecode:
    fake = _FakeDecode()
    monkeypatch.setattr(hdr_engine, "decode_linear_raw", fake)
    return fake


def _add_photo(store: M0Store, media: Path | None, stem: str = "_NJS0001", *,
               write: bool = True, mean_prev: float | None = MEAN_PREV) -> int:
    """One ARW photo of the shoot in the store, its file under media when write."""
    rel = f"{REL_DIR}/{stem}.ARW"
    abs_path = (media or Path("/m")) / REL_DIR / f"{stem}.ARW"
    if write and media is not None:
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(b"II*\x00" + b"\x00" * 4092 + stem.encode() + b"\x00" * 64)
    group = LogicalPhotoGroup(shoot=SHOOT, rel_dir=REL_DIR, stem=stem)
    group.raw_files.append(ScannedFile(REL_DIR, stem, "arw", rel, abs_path, FileKind.RAW_NATIVE,
                                       4096 + len(stem) + 64, 1_747_450_000.0))
    pid, _ = store.reconcile_scanned_group(group)
    assert pid is not None
    if mean_prev is not None:
        store.save_quality_metrics(pid, {"mean_prev": mean_prev})
    return pid


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _check_ultrahdr(data: bytes) -> tuple[np.ndarray, hdr_engine.GainMapMetadata]:
    primary, gainmap, meta = parse_ultrahdr_jpeg(data)
    img = cv2.imdecode(np.frombuffer(primary, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    assert cv2.imdecode(np.frombuffer(gainmap, np.uint8), cv2.IMREAD_GRAYSCALE) is not None
    assert meta.gain_map_max > 0.5 and not meta.base_rendition_is_hdr
    return img, meta


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    media = tmp_path / "dslr"
    media.mkdir()
    return Settings(media_root=media, thumbs_dir=tmp_path / "cache" / "thumbs",
                    previews_dir=tmp_path / "cache" / "previews",
                    hdr_export_dir=tmp_path / "exports", exiftool_pool_size=1)


@pytest.fixture
def mem_store() -> InMemoryM0Store:
    return InMemoryM0Store()


@pytest.fixture
def broker() -> InMemoryJobBroker:
    return InMemoryJobBroker()


@pytest.fixture
def client(settings, mem_store, broker) -> Iterator[TestClient]:
    with TestClient(create_server_app(settings, store=mem_store, broker=broker)) as c:
        yield c


class _NoExif:
    def extract_many(self, paths):
        raise AssertionError("an hdr_export job never runs ExifTool")

    def close(self) -> None:
        pass


@pytest.fixture
def runner(settings, mem_store, broker) -> Iterator[IngestAndCacheJobRunner]:
    with IngestAndCacheJobRunner(settings, mem_store, broker, exif_pool=_NoExif()) as r:
        yield r


def _postgres_store() -> Iterator[PostgresM0Store]:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    from rawselect.db import apply_migrations

    schema = f"rawselect_hdr_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(LIVE_DB_URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        conn.execute(f'SET search_path TO "{schema}", public')
        apply_migrations(conn)
    pool = ConnectionPool(LIVE_DB_URL, min_size=1, max_size=4, open=True,
                          kwargs={"row_factory": dict_row,
                                  "options": f"-c search_path={schema},public"})
    try:
        yield PostgresM0Store(pool, owns_pool=True)
    finally:
        pool.close()
        with psycopg.connect(LIVE_DB_URL, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture(params=[
    "memory",
    pytest.param("postgres", marks=pytest.mark.skipif(
        not LIVE_DB_URL, reason="set RAWSELECT_TEST_DB_URL to a scratch database")),
])
def any_store(request) -> Iterator[M0Store]:
    if request.param == "memory":
        yield InMemoryM0Store()
    else:
        yield from _postgres_store()


# ---------------------------------------------------------------------------
# migration, settings, helpers
# ---------------------------------------------------------------------------

def test_migration_0003_is_discovered_and_well_formed():
    found = dict(discover_migrations())
    assert "0003_hdr_recipes" in found
    assert list(found)[:3] == ["0001_init", "0002_three_track_sources", "0003_hdr_recipes"]
    raw = found["0003_hdr_recipes"].read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    sql = raw.decode("utf-8")
    code = "\n".join(ln.split("--", 1)[0] for ln in sql.splitlines()).upper()
    assert "BEGIN" not in code and "COMMIT" not in code
    assert "CREATE TABLE IF NOT EXISTS HDR_RECIPES" in code
    assert "REFERENCES PHOTOS(ID) ON DELETE CASCADE" in code
    for col in ("PRESET", "PARAMS", "UPDATED_AT", "LAST_EXPORTED_AT", "LAST_EXPORT_RELPATH"):
        assert col in code


def test_settings_hdr_export_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("RAWSELECT_HDR_EXPORT_DIR", raising=False)
    assert Settings().hdr_export_dir is None
    monkeypatch.setenv("RAWSELECT_HDR_EXPORT_DIR", "")
    assert Settings().hdr_export_dir is None
    monkeypatch.setenv("RAWSELECT_HDR_EXPORT_DIR", str(tmp_path))
    assert Settings().hdr_export_dir == tmp_path


def test_resolve_media_file_stays_inside_the_root(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.ARW").write_bytes(b"x")
    (tmp_path / "secret.txt").write_bytes(b"s")
    assert resolve_media_file(tmp_path, "a/x.ARW") == (tmp_path / "a" / "x.ARW").resolve()
    assert resolve_media_file(tmp_path, "a\\x.ARW") == (tmp_path / "a" / "x.ARW").resolve()
    for bad in ("../secret.txt", "a/../../secret.txt", "C:/Windows/win.ini", ""):
        with pytest.raises(ValueError):
            resolve_media_file(tmp_path / "a", bad)
    with pytest.raises(FileNotFoundError):
        resolve_media_file(tmp_path, "a/missing.ARW")
    with pytest.raises(FileNotFoundError):        # a directory is not a pixel file
        resolve_media_file(tmp_path, "a")


def test_attachment_header():
    assert _attachment("_NJS0001_hdr.jpg") == 'attachment; filename="_NJS0001_hdr.jpg"'
    h = _attachment("夜景_hdr.jpg")
    assert h.isascii() and 'filename="___hdr.jpg"' in h
    assert "filename*=UTF-8''%E5%A4%9C%E6%99%AF_hdr.jpg" in h


def test_linear_cache_is_a_bounded_lru():
    cache = _LinearRawCache(max_entries=3)
    loads: list[str] = []

    def loader(k):
        def load():
            loads.append(k)
            return _linear(8, 8)
        return load

    a = cache.get_or_load("a", loader("a"))
    assert cache.get_or_load("a", loader("a")) is a
    for k in ("b", "c"):
        cache.get_or_load(k, loader(k))
    cache.get_or_load("a", loader("a"))            # a is now the newest
    cache.get_or_load("d", loader("d"))            # evicts b, the oldest
    assert len(cache) == 3
    cache.get_or_load("a", loader("a"))
    cache.get_or_load("b", loader("b"))
    assert loads == ["a", "b", "c", "d", "b"]
    with pytest.raises(RuntimeError):              # a failed load caches nothing
        cache.get_or_load("e", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert len(cache) == 3


def test_linear_cache_concurrent_misses_decode_once():
    cache = _LinearRawCache(max_entries=3)
    calls = []
    gate = threading.Event()

    def slow():
        calls.append(1)
        gate.wait(5)
        return _linear(8, 8)

    out = []
    threads = [threading.Thread(target=lambda: out.append(cache.get_or_load("k", slow)))
               for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.1)
    gate.set()
    for t in threads:
        t.join(5)
    assert len(calls) == 1 and len(out) == 4 and all(o is out[0] for o in out)


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------

def test_store_hdr_recipe_lifecycle(any_store):
    pid = _add_photo(any_store, None, write=False)
    assert any_store.get_hdr_recipe(pid) is None
    assert any_store.delete_hdr_recipe(pid) is False

    params = HdrRecipe(exposure_ev=0.5, highlights=-0.3, preset="natural").to_dict()
    row = any_store.save_hdr_recipe(pid, params, "natural")
    assert row["photo_id"] == pid and row["preset"] == "natural"
    assert row["params"] == params and isinstance(row["updated_at"], str)
    assert row["last_exported_at"] is None and row["last_export_relpath"] is None
    assert any_store.get_hdr_recipe(pid) == row

    exported = any_store.mark_hdr_exported(pid, f"{SHOOT}/_NJS0001_hdr.jpg")
    assert exported["params"] == params                       # the recipe is kept
    assert exported["last_export_relpath"] == f"{SHOOT}/_NJS0001_hdr.jpg"
    assert isinstance(exported["last_exported_at"], str)

    again = any_store.save_hdr_recipe(pid, HdrRecipe(contrast=0.2).to_dict(), None)
    assert again["preset"] is None and again["params"]["contrast"] == pytest.approx(0.2)
    assert again["last_export_relpath"] == exported["last_export_relpath"]   # kept on update
    assert again["last_exported_at"] == exported["last_exported_at"]

    assert any_store.delete_hdr_recipe(pid) is True
    assert any_store.get_hdr_recipe(pid) is None
    assert any_store.delete_hdr_recipe(pid) is False


def test_store_mark_exported_without_recipe_stores_the_default(any_store):
    pid = _add_photo(any_store, None, write=False)
    row = any_store.mark_hdr_exported(pid, "s/x_hdr.jpg")
    assert row["params"] == HdrRecipe().to_dict() and row["preset"] is None
    assert row["last_export_relpath"] == "s/x_hdr.jpg"
    assert any_store.get_hdr_recipe(pid)["last_export_relpath"] == "s/x_hdr.jpg"


def test_store_hdr_recipe_unknown_photo(any_store):
    with pytest.raises(KeyError):
        any_store.save_hdr_recipe(4242, HdrRecipe().to_dict())
    with pytest.raises(KeyError):
        any_store.mark_hdr_exported(4242, "x")
    assert any_store.get_hdr_recipe(4242) is None
    assert any_store.delete_hdr_recipe(4242) is False


# ---------------------------------------------------------------------------
# server: recipe
# ---------------------------------------------------------------------------

def test_get_recipe_defaults_and_presets(client, mem_store, settings):
    pid = _add_photo(mem_store, settings.media_root)
    r = client.get(f"/api/v1/photos/{pid}/hdr/recipe")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body == {
        "photo_id": pid, "saved": False, "recipe": HdrRecipe().to_dict(),
        "presets": {name: p.to_dict() for name, p in HDR_PRESETS.items()},
        "updated_at": None, "last_exported_at": None, "last_export_relpath": None,
        "export_dir_configured": True}
    assert set(body["recipe"]) == RECIPE_KEYS
    assert set(body["presets"]) == {"natural", "vivid_daylight", "night_neon"}
    assert client.get("/api/v1/photos/999/hdr/recipe").status_code == 404


def test_put_recipe_clamps_merges_and_saves(client, mem_store, settings):
    pid = _add_photo(mem_store, settings.media_root)
    r = client.put(f"/api/v1/photos/{pid}/hdr/recipe",
                   json={"exposure_ev": 9.0, "hdr_headroom_ev": 0.1, "saturation": 0.2,
                         "preset": "vivid_daylight", "unknown_key": 1})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["saved"] is True and isinstance(body["updated_at"], str)
    rec = body["recipe"]
    assert rec["exposure_ev"] == 3.0 and rec["hdr_headroom_ev"] == 0.5    # clamped
    assert rec["saturation"] == pytest.approx(0.2) and rec["preset"] == "vivid_daylight"
    assert set(rec) == RECIPE_KEYS

    # a partial PUT only changes what it names
    r = client.put(f"/api/v1/photos/{pid}/hdr/recipe", json={"contrast": -0.2})
    rec = r.json()["recipe"]
    assert rec["contrast"] == pytest.approx(-0.2) and rec["exposure_ev"] == 3.0
    assert rec["preset"] == "vivid_daylight"
    assert client.get(f"/api/v1/photos/{pid}/hdr/recipe").json()["recipe"] == rec
    assert mem_store.get_hdr_recipe(pid)["preset"] == "vivid_daylight"

    assert client.put("/api/v1/photos/999/hdr/recipe", json={}).status_code == 404
    assert client.put(f"/api/v1/photos/{pid}/hdr/recipe",
                      json={"exposure_ev": "bright"}).status_code == 422


def test_delete_recipe_resets(client, mem_store, settings):
    pid = _add_photo(mem_store, settings.media_root)
    client.put(f"/api/v1/photos/{pid}/hdr/recipe", json={"exposure_ev": 1.0})
    r = client.delete(f"/api/v1/photos/{pid}/hdr/recipe")
    assert r.status_code == 200
    assert r.json()["saved"] is False and r.json()["recipe"] == HdrRecipe().to_dict()
    assert client.get(f"/api/v1/photos/{pid}/hdr/recipe").json()["saved"] is False
    assert client.delete(f"/api/v1/photos/{pid}/hdr/recipe").status_code == 200   # idempotent
    assert client.delete("/api/v1/photos/999/hdr/recipe").status_code == 404


def test_export_dir_configured_flag(settings, mem_store, broker):
    unset = settings.model_copy(update={"hdr_export_dir": None})
    with TestClient(create_server_app(unset, store=mem_store, broker=broker)) as c:
        pid = _add_photo(mem_store, settings.media_root)
        assert c.get(f"/api/v1/photos/{pid}/hdr/recipe").json()["export_dir_configured"] is False


# ---------------------------------------------------------------------------
# server: preview and download
# ---------------------------------------------------------------------------

def test_preview_renders_ultrahdr_and_reuses_the_decode(client, mem_store, settings, decode):
    pid = _add_photo(mem_store, settings.media_root)
    r = client.post(f"/api/v1/photos/{pid}/hdr/preview", json={"exposure_ev": 0.3})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/jpeg"
    assert r.headers["cache-control"] == "no-store"
    img, meta = _check_ultrahdr(r.content)
    assert img.shape[:2] == (320, 480)
    assert float(r.headers["X-HDR-Headroom-Max"]) == pytest.approx(meta.gain_map_max, abs=1e-3)
    assert float(r.headers["X-HDR-Peak-Linear"]) == pytest.approx(6.0)
    assert float(r.headers["X-HDR-Base-Gain"]) == pytest.approx(1.25)

    (call,) = decode.calls
    assert call["half_size"] is True and call["max_long_side"] == 1600
    assert call["target_mean_srgb"] == MEAN_PREV
    assert Path(call["source"]) == (settings.media_root / REL_DIR / "_NJS0001.ARW").resolve()

    # another slider position: same decode, different pixels
    r2 = client.post(f"/api/v1/photos/{pid}/hdr/preview",
                     json={"exposure_ev": -1.0, "hdr_headroom_ev": 3.5, "quality": 70})
    assert r2.status_code == 200 and len(decode.calls) == 1
    _check_ultrahdr(r2.content)
    assert r2.content != r.content

    # another size is another cache entry
    r3 = client.post(f"/api/v1/photos/{pid}/hdr/preview", json={"max_long_side": 256})
    assert r3.status_code == 200 and len(decode.calls) == 2
    assert _check_ultrahdr(r3.content)[0].shape[1] == 256
    assert len(client.app.state.hdr_linear_cache) == 2


def test_preview_defaults_to_the_saved_recipe(client, mem_store, settings, decode, monkeypatch):
    pid = _add_photo(mem_store, settings.media_root)
    seen: list[HdrRecipe] = []
    real = hdr_engine.render_hdr_jpeg
    monkeypatch.setattr(hdr_engine, "render_hdr_jpeg",
                        lambda linear, recipe=None, **kw: seen.append(recipe) or real(
                            linear, recipe, **kw))
    client.put(f"/api/v1/photos/{pid}/hdr/recipe", json={"shadows": 0.4, "preset": "natural"})
    assert client.post(f"/api/v1/photos/{pid}/hdr/preview", json={}).status_code == 200
    assert client.post(f"/api/v1/photos/{pid}/hdr/preview",
                       json={"highlights": -0.5}).status_code == 200
    assert seen[0].shadows == pytest.approx(0.4) and seen[0].preset == "natural"
    assert seen[1].shadows == pytest.approx(0.4) and seen[1].highlights == pytest.approx(-0.5)


def test_preview_errors(client, mem_store, settings, monkeypatch):
    assert client.post("/api/v1/photos/999/hdr/preview", json={}).status_code == 404
    gone = _add_photo(mem_store, settings.media_root, "_GONE", write=False)
    assert client.post(f"/api/v1/photos/{gone}/hdr/preview", json={}).status_code == 404
    pid = _add_photo(mem_store, settings.media_root)
    for bad in ({"max_long_side": 100}, {"max_long_side": 4096}, {"quality": 99}):
        assert client.post(f"/api/v1/photos/{pid}/hdr/preview", json=bad).status_code == 422
    monkeypatch.setattr(hdr_engine, "decode_linear_raw",
                        _FakeDecode(RawCorruptError("_NJS0001.ARW: data error")))
    r = client.post(f"/api/v1/photos/{pid}/hdr/preview", json={})
    assert r.status_code == 422 and "data error" in r.json()["detail"]
    assert len(client.app.state.hdr_linear_cache) == 0


def test_download_full_res_attachment(client, mem_store, settings, decode, monkeypatch):
    pid = _add_photo(mem_store, settings.media_root)
    client.put(f"/api/v1/photos/{pid}/hdr/recipe", json={"exposure_ev": 0.7})
    seen: list[HdrRecipe] = []
    real = hdr_engine.render_hdr_jpeg
    monkeypatch.setattr(hdr_engine, "render_hdr_jpeg",
                        lambda linear, recipe=None, **kw: seen.append(recipe) or real(
                            linear, recipe, **kw))
    before = _snapshot(settings.media_root)
    r = client.get(f"/api/v1/photos/{pid}/hdr/download")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/jpeg"
    assert r.headers["content-disposition"] == 'attachment; filename="_NJS0001_hdr.jpg"'
    assert r.headers["cache-control"] == "no-store"
    _, meta = _check_ultrahdr(r.content)
    assert float(r.headers["X-HDR-Headroom-Max"]) == pytest.approx(meta.gain_map_max, abs=1e-3)
    (call,) = decode.calls
    assert call["half_size"] is False and call["max_long_side"] is None
    assert call["target_mean_srgb"] == MEAN_PREV
    assert seen[0].exposure_ev == pytest.approx(0.7)
    assert _snapshot(settings.media_root) == before                   # the library is read only

    r = client.get(f"/api/v1/photos/{pid}/hdr/download?half_size=true&quality=70")
    assert r.status_code == 200 and decode.calls[-1]["half_size"] is True
    assert client.get(f"/api/v1/photos/{pid}/hdr/download?quality=30").status_code == 422
    assert client.get("/api/v1/photos/999/hdr/download").status_code == 404


# ---------------------------------------------------------------------------
# batch export: server + worker
# ---------------------------------------------------------------------------

def test_hdr_export_job_needs_an_export_dir(settings, mem_store, broker):
    unset = settings.model_copy(update={"hdr_export_dir": None})
    with TestClient(create_server_app(unset, store=mem_store, broker=broker)) as c:
        r = c.post("/api/v1/jobs/hdr-export", json={"photo_ids": [1]})
        assert r.status_code == 400 and "RAWSELECT_HDR_EXPORT_DIR" in r.json()["detail"]
    inside = settings.model_copy(update={"hdr_export_dir": settings.media_root / "exports"})
    with TestClient(create_server_app(inside, store=mem_store, broker=broker)) as c:
        assert c.post("/api/v1/jobs/hdr-export", json={"photo_ids": [1]}).status_code == 400
    assert mem_store.list_jobs() == []


def test_hdr_export_job_validation(client, mem_store):
    for bad in ({"photo_ids": []}, {}, {"photo_ids": [0]}, {"photo_ids": [1], "quality": 10}):
        assert client.post("/api/v1/jobs/hdr-export", json=bad).status_code == 422
    assert mem_store.list_jobs() == []


def test_hdr_export_end_to_end(client, mem_store, broker, runner, settings, decode):
    media = settings.media_root
    a = _add_photo(mem_store, media, "_NJS0001")
    b = _add_photo(mem_store, media, "_NJS0002", mean_prev=None)
    gone = _add_photo(mem_store, media, "_NJS0003", write=False)
    client.put(f"/api/v1/photos/{a}/hdr/recipe", json={"preset": "night_neon",
                                                       "hdr_headroom_ev": 3.0})
    before = _snapshot(media)

    r = client.post("/api/v1/jobs/hdr-export",
                    json={"photo_ids": [a, gone, b, a, 999], "quality": 90})
    assert r.status_code == 202, r.text
    started = r.json()
    assert started["status"] == "queued" and started["photo_count"] == 4     # deduplicated
    job_id = started["job_id"]
    row = client.get(f"/api/v1/jobs/{job_id}").json()
    assert row["job_type"] == "hdr_export" and row["status"] == "queued"
    assert row["target_dir"] is None and row["mode"] == "cull"

    job = runner.run_async(broker.dequeue(timeout=5))
    assert job is not None and job.job_type == "hdr_export"
    assert job.params == {"photo_ids": [a, gone, b, 999], "quality": 90}
    summary = runner.run_job(job)

    assert summary["status"] == "done", summary
    assert summary["exported"] == 2 and summary["photos"] == 4
    assert {e["photo_id"] for e in summary["errors"]} == {gone, 999}
    assert [f["relpath"] for f in summary["files"]] == [f"{SHOOT}/_NJS0001_hdr.jpg",
                                                        f"{SHOOT}/_NJS0002_hdr.jpg"]
    job_row = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job_row["status"] == "done" and job_row["stage_current"] == "hdr_export"
    assert job_row["done_count"] == job_row["total_count"] == 4

    export = settings.hdr_export_dir
    assert sorted(p.relative_to(export).as_posix() for p in export.rglob("*")
                  if p.is_file()) == [f"{SHOOT}/_NJS0001_hdr.jpg", f"{SHOOT}/_NJS0002_hdr.jpg"]
    for stem in ("_NJS0001", "_NJS0002"):
        _check_ultrahdr((export / SHOOT / f"{stem}_hdr.jpg").read_bytes())
    assert all(c["half_size"] is False for c in decode.calls)
    assert [c["target_mean_srgb"] for c in decode.calls] == [MEAN_PREV, None]

    rec_a = client.get(f"/api/v1/photos/{a}/hdr/recipe").json()
    assert rec_a["recipe"]["preset"] == "night_neon"                    # the saved recipe kept
    assert rec_a["last_export_relpath"] == f"{SHOOT}/_NJS0001_hdr.jpg"
    assert isinstance(rec_a["last_exported_at"], str)
    rec_b = mem_store.get_hdr_recipe(b)
    assert rec_b["last_export_relpath"] == f"{SHOOT}/_NJS0002_hdr.jpg"
    assert mem_store.get_hdr_recipe(gone) is None

    assert _snapshot(media) == before                    # /media/dslr untouched, nothing added

    # a re-export replaces the file atomically and leaves no temp files behind
    again = runner.run_hdr_export_job(str(uuid.uuid4()), [a])
    assert again["status"] == "done" and again["exported"] == 1
    assert not [p for p in export.rglob("*.tmp")]


def test_hdr_export_job_fails_cleanly_without_export_dir(settings, mem_store, broker, decode):
    unset = settings.model_copy(update={"hdr_export_dir": None})
    pid = _add_photo(mem_store, settings.media_root)
    with IngestAndCacheJobRunner(unset, mem_store, broker, exif_pool=_NoExif()) as r:
        job_id = str(uuid.uuid4())
        summary = r.run_job(Job("hdr_export", {"photo_ids": [pid]}, job_id=job_id))
    assert summary["status"] == "failed" and "RAWSELECT_HDR_EXPORT_DIR" in summary["error"]
    row = mem_store.get_job(job_id)
    assert row["status"] == "failed" and row["job_type"] == "hdr_export"
    assert "RAWSELECT_HDR_EXPORT_DIR" in row["error"]
    assert decode.calls == []


def test_hdr_export_refuses_an_export_dir_inside_the_library(settings, mem_store, broker,
                                                             decode):
    inside = settings.model_copy(update={"hdr_export_dir": settings.media_root / "hdr"})
    pid = _add_photo(mem_store, settings.media_root)
    before = _snapshot(settings.media_root)
    with IngestAndCacheJobRunner(inside, mem_store, broker, exif_pool=_NoExif()) as r:
        summary = r.run_job(Job("hdr_export", {"photo_ids": [pid]}, job_id=str(uuid.uuid4())))
    assert summary["status"] == "failed" and "inside the media root" in summary["error"]
    assert _snapshot(settings.media_root) == before and decode.calls == []
