"""End-to-end M2 (docs/architecture.md §5.2, §5.2b, §8 M2): server -> broker -> worker -> ml.

The worker is the real IngestAndCacheJobRunner with its SequentialRawPrefetcher and decode pool;
rawselect-ml is the real FastAPI app with the real dinov2_s / siglip2_b16 / crop_blur_iqa
handlers, reached in-process through MlServiceClient.for_app, with stub backends instead of
weights. What is faked: ExifTool (fixed EXIF per file), LibRaw (the synthetic RAW files carry a
tag; decode_raw_half returns the half image registered for it) and YuNet / FaceLandmarker (faces
registered per half image). The half-decode diagnostics, the 1:1 crop, the cull engine, both
stores' M2 paths and the HTTP API all run for real."""
from __future__ import annotations

import io
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from rawselect.common import PreviewColorSpace, Settings
from rawselect.common.types import CullTier
from rawselect.imaging import DecodedHalf, RawCorruptError
from rawselect.ingest import ExtractedExif
from rawselect.ml_service import (
    PORTRAIT_AWARE_PROMPTS,
    SCENE_CATEGORIES,
    GpuModelManager,
    MlServiceClient,
    create_ml_app,
    crop_blur_iqa_handler,
    dinov2_handler,
    siglip2_handler,
)
from rawselect.queue import InMemoryJobBroker
from rawselect.server.app import create_server_app
from rawselect.stages import DetectedFaceDiagnostic
from rawselect.stages import face_and_classical as fac
from rawselect.worker import IngestAndCacheJobRunner, InMemoryM0Store
from rawselect.worker import runner as runner_mod
from rawselect.worker.runner import SequentialRawPrefetcher, recull_shoot

SHOOT = "2026-10-18"
REL_DIR = f"2026/{SHOOT}"
T0 = 1_792_300_000.0

# the EXIF header fallback reads the synthetic files' fake TIFF header
pytestmark = pytest.mark.filterwarnings("ignore:Truncated File Read:UserWarning")


# ---------------------------------------------------------------------------
# synthetic pixels
# ---------------------------------------------------------------------------

def textured(h: int, w: int, seed: int) -> np.ndarray:
    """Natural-ish 1/f grey texture as uint8 RGB (as in test_m2_stages_and_cull)."""
    rng = np.random.default_rng(seed)
    spec = np.fft.fft2(rng.standard_normal((h, w)))
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    spec /= np.maximum(np.hypot(fx, fy), 1.0 / max(h, w))
    img = np.real(np.fft.ifft2(spec))
    img = (img - img.mean()) / img.std() * 45 + 128
    g = np.clip(img, 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def pillbox(rgb: np.ndarray, r: float = 3.5) -> np.ndarray:
    n = int(math.ceil(r)) * 2 + 1
    yy, xx = np.mgrid[:n, :n] - n // 2
    k = (np.hypot(xx, yy) <= r).astype(np.float32)
    return cv2.filter2D(rgb, -1, k / k.sum())


def motion_blur(rgb: np.ndarray, length: int = 9, angle: float = 25.0) -> np.ndarray:
    k = np.zeros((length * 2 + 1, length * 2 + 1), np.float32)
    dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    for t in np.linspace(-length / 2, length / 2, length * 8):
        k[int(round(length + t * dy)), int(round(length + t * dx))] = 1.0
    return cv2.filter2D(rgb, -1, k / k.sum())


def lower_contrast(rgb: np.ndarray, f: float) -> np.ndarray:
    return np.clip((rgb.astype(np.float32) - 128) * f + 128, 0, 255).astype(np.uint8)


def tinted(rgb: np.ndarray, channel: int) -> np.ndarray:
    """Keep one channel, dim the others: the stub SigLIP reads the dominant channel
    (0 red -> portrait, 1 green -> documentary, 2 blue -> landscape)."""
    out = rgb.astype(np.float32) * 0.55
    out[..., channel] = rgb[..., channel]
    return out.astype(np.uint8)


def jpeg(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return buf.tobytes()


def write_raw(path: Path, tag: str, preview: np.ndarray, *, truncate: bool = False) -> Path:
    """A TIFF-ish header carrying `tag`, then the embedded JPEG preview; a corrupt one ends
    right after the preview."""
    path.parent.mkdir(parents=True, exist_ok=True)
    head = b"II*\x00" + f"TAG:{tag};".encode("ascii")
    body = head + b"\x00" * (4096 - len(head)) + jpeg(preview)
    path.write_bytes(body if truncate else body + b"\x00" * 4096)
    return path


def tag_of(data: bytes) -> str:
    start = data.index(b"TAG:") + 4
    return data[start:data.index(b";", start)].decode("ascii")


# ---------------------------------------------------------------------------
# fakes: LibRaw, faces, ExifTool
# ---------------------------------------------------------------------------

THUMB = np.random.default_rng(7).integers(0, 255, 32 * 32, dtype=np.uint8).tobytes()


def face(code: int, eye: float, blink: float) -> DetectedFaceDiagnostic:
    return DetectedFaceDiagnostic(0, (0.40, 0.30, 0.10, 0.15), 0.95, 0.15, (0.45, 0.35),
                                  eye_sharpness_max=eye + 0.2, eye_sharpness_min=eye,
                                  face_sharpness=eye, blink_score=blink, thumb_gray=THUMB)


class FakeLibRaw:
    """decode_raw_half stand-in: the half image registered for the file's tag (pixel (0, 0)
    carries the tag's face code), RawCorruptError for the truncated file. Records the calls."""

    def __init__(self) -> None:
        self.halves: dict[str, tuple[np.ndarray, list[DetectedFaceDiagnostic]]] = {}
        self.faces: dict[int, list[DetectedFaceDiagnostic]] = {}
        self.calls: list[str] = []
        self.threads: set[str] = set()
        self._lock = threading.Lock()

    def register(self, tag: str, half: np.ndarray, faces=()) -> None:
        code = len(self.halves) + 1
        half = half.copy()
        half[0, 0] = (code, 201, 202)
        self.halves[tag] = (half, list(faces))
        self.faces[code] = list(faces)

    def decode(self, data) -> DecodedHalf:
        tag = tag_of(bytes(data))
        with self._lock:
            self.calls.append(tag)
            self.threads.add(threading.current_thread().name)
        if tag not in self.halves:
            raise RawCorruptError(f"{tag}: truncated (LibRaw: Unexpected end of file)")
        half = self.halves[tag][0]
        return DecodedHalf(half, half.shape[1], half.shape[0], raw_flip=0,
                           sensor_width=half.shape[1] * 2, sensor_height=half.shape[0] * 2)

    def detect_faces(self, rgb, g, yunet_path, landmarker_path=None, *, af_point_norm=None):
        if tuple(rgb[0, 0, 1:]) != (201, 202):
            return []
        return [DetectedFaceDiagnostic(**{k: getattr(f, k) for k in f.__slots__})
                for f in self.faces.get(int(rgb[0, 0, 0]), [])]


class FakeExif:
    """ExifTool stand-in: capture time, shutter and focal length per file stem."""

    def __init__(self, by_stem: dict[str, dict]) -> None:
        self.by_stem = by_stem

    def extract_many(self, paths):
        return [ExtractedExif(colorspace=PreviewColorSpace.SRGB, camera_make="SONY",
                              camera_model="ILCE-7RM3", iso=400, f_number=1.8,
                              focal_length_mm=85.0, **self.by_stem[Path(p).stem])
                for p in paths]

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# stub model backends behind the real handlers
# ---------------------------------------------------------------------------

class StubDino:
    """Embedding = pooled 8x8 colour layout; saliency = patch brightness."""
    dim = 384
    method = "stub"

    def __init__(self, device: str) -> None:
        self.device = device

    def forward(self, x):
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, 8).flatten(1)
        sal = torch.nn.functional.avg_pool2d(x.mean(1, keepdim=True), 14)[:, 0]
        return torch.cat([pooled, pooled.abs()], 1), sal


def _axis(i: int, dim: int = 768) -> torch.Tensor:
    v = torch.zeros(dim)
    v[i] = 1.0
    return v


WEDDING_WORDS = ("婚礼", "情侣", "wedding", "couple", "bride")


class StubSiglip:
    """Images point along the axis of their dominant channel; the category prompts along their
    category's axis; a query naming a wedding / couple along the portrait axis."""
    dim = 768

    def __init__(self, device: str) -> None:
        self.device = device

    def encode_texts(self, texts):
        out = []
        for t in texts:
            cat = next((c for c, ps in PORTRAIT_AWARE_PROMPTS.items() if t in ps), None)
            if cat is None and any(w in t for w in WEDDING_WORDS):
                cat = "portrait"
            if cat is None:
                out.append(_axis(100 + sum(map(ord, t)) % 600))
            else:
                out.append(_axis(SCENE_CATEGORIES.index(cat)) * 2.0 + _axis(700) * 0.3)
        return torch.stack(out).to(self.device)

    def encode_images(self, imgs):
        return torch.stack([_axis(int(im.float().mean((1, 2)).argmax())) * 5.0 + _axis(700)
                            for im in imgs]).to(self.device)


def iqa_scores(s: float) -> dict[str, float]:
    """Crop scores from log1p(Laplacian variance), calibrated on the synthetic textures: sharp
    ~8.4 -> ~0.84, the 3.5 px pillbox ~3.4 -> 0, the 9 px motion blur ~5.4 -> ~0.24."""
    t = min(max((s - 4.2) / 5.0, 0.0), 1.0)
    return {"topiq_crop": t, "arniqa_crop": max(0.0, t - 0.03), "liqe_score": 1.0 + 4.0 * t,
            "liqe_blur_prob": 1.0 - t}


class StubIqa:
    def __init__(self, device: str) -> None:
        self.device = device

    def score(self, x):
        out: dict[str, list] = {k: [] for k in ("topiq_crop", "arniqa_crop", "liqe_score",
                                                "liqe_blur_prob")}
        lum = torch.tensor([0.299, 0.587, 0.114], device=x.device).view(3, 1, 1)
        for im in x:
            g = ((im * lum).sum(0) * 255.0).float().cpu().numpy()
            s = float(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var()))
            for k, v in iqa_scores(s).items():
                out[k].append(v)
        return out


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    media = tmp_path / "dslr"
    media.mkdir()
    return Settings(media_root=media, thumbs_dir=tmp_path / "cache" / "thumbs",
                    previews_dir=tmp_path / "cache" / "previews",
                    models_dir=tmp_path / "models", raw_decode_workers=2,
                    prefer_nvjpeg=False)


@pytest.fixture
def ml(settings) -> MlServiceClient:
    Path(settings.previews_dir).mkdir(parents=True, exist_ok=True)
    app = create_ml_app(settings, manager=GpuModelManager(), register_builtins=False,
                        handlers={"dinov2_s": dinov2_handler(StubDino),
                                  "siglip2_b16": siglip2_handler(StubSiglip),
                                  "crop_blur_iqa": crop_blur_iqa_handler(StubIqa)})
    client = MlServiceClient.for_app(app)
    yield client
    client.close()


@pytest.fixture
def libraw(monkeypatch) -> FakeLibRaw:
    fake = FakeLibRaw()
    monkeypatch.setattr(runner_mod, "decode_raw_half", fake.decode)
    monkeypatch.setattr(fac, "detect_faces", fake.detect_faces)
    return fake


def _work_one(runner: IngestAndCacheJobRunner, broker: InMemoryJobBroker) -> dict:
    job = runner.run_async(broker.dequeue(timeout=5))
    assert job is not None, "the server enqueued nothing"
    return runner.run_job(job)


def _image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


def _dims(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def _by_stem(store: InMemoryM0Store) -> dict[str, dict]:
    return {p["stem"]: p for p in store.list_photos(limit=1000)}


# ---------------------------------------------------------------------------
# the prefetcher on its own
# ---------------------------------------------------------------------------

def test_sequential_prefetcher_reads_in_order_bounded_and_hands_on_errors(tmp_path):
    paths = []
    for i in (5, 1, 4, 2, 3, 0):
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(bytes([i]) * 1000)
        paths.append(p)
    items = [(p.name, p) for p in paths] + [("zz_missing.bin", tmp_path / "zz_missing.bin")]
    seen, ahead = [], []
    with SequentialRawPrefetcher(items, lambda it: it[1], sort_key=lambda it: it[0],
                                 maxsize=2) as pf:
        time.sleep(0.3)                     # the reader fills the queue and has to wait
        ahead.append(len(pf.order))
        for item, data in pf:
            seen.append((item[0], data if isinstance(data, Exception) else data[0]))
    assert ahead[0] <= 2 + 1                # queue of 2, plus the one blocked in put()
    assert [s[0] for s in seen] == sorted(name for name, _ in items)
    assert [s[1] for s in seen[:-1]] == [0, 1, 2, 3, 4, 5]
    assert isinstance(seen[-1][1], FileNotFoundError)
    assert pf.bytes_read == 6000


def test_sequential_prefetcher_feeds_many_consumers_each_item_once(tmp_path):
    items = []
    for i in range(40):
        p = tmp_path / f"{i:03d}.bin"
        p.write_bytes(b"x" * (i + 1))
        items.append(p)
    got: list[int] = []
    lock = threading.Lock()

    def consume(pf):
        for _item, data in pf:
            with lock:
                got.append(len(data))

    with SequentialRawPrefetcher(items, lambda p: p, maxsize=3) as pf:
        threads = [threading.Thread(target=consume, args=(pf,)) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
    assert sorted(got) == list(range(1, 41))


# ---------------------------------------------------------------------------
# ingest_only vs cull
# ---------------------------------------------------------------------------

def test_ingest_only_skips_the_half_decode_then_cull_decodes_each_file_once(
        settings, ml, libraw):
    day = settings.media_root / REL_DIR
    portrait = tinted(textured(1080, 1616, seed=11), 0)
    landscape = tinted(textured(1080, 1616, seed=12), 2)
    write_raw(day / "_NJS0102.ARW", "B", landscape)
    write_raw(day / "_NJS0101.ARW", "A", portrait)
    write_raw(day / "_NJS0103.DNG", "C", cv2.resize(portrait, (1024, 683)))
    for tag, seed in (("A", 21), ("B", 22), ("C", 23)):
        libraw.register(tag, textured(1600, 2400, seed=seed))
    exif = FakeExif({"_NJS0101": {"capture_epoch": T0}, "_NJS0102": {"capture_epoch": T0 + 1},
                     "_NJS0103": {"capture_epoch": T0 + 2}})
    store = InMemoryM0Store()
    settings.raw_decode_workers = 1             # one consumer: decode order == read order
    with IngestAndCacheJobRunner(settings, store, InMemoryJobBroker(), exif_pool=exif,
                                 ml_client=ml) as runner:
        s1 = runner.run_scan_job(store.create_job("scan", REL_DIR, mode="ingest_only")["id"],
                                 REL_DIR, mode="ingest_only")
        assert s1["status"] == "done" and s1["errors"] == [], s1
        assert s1["mode"] == "ingest_only" and s1["ml"]["embedded"] == 3
        assert libraw.calls == []                                   # no half decode at all
        assert s1["diagnostic"]["ran"] == 0 and s1["cull"] == {}

        photos = _by_stem(store)
        ids = [p["id"] for p in photos.values()]
        assert store.missing_embeddings("dinov2_s", ids) == []
        assert store.missing_embeddings("siglip2_b16", ids) == []
        assert {len(v) for v in store.get_embeddings_for_shoot(SHOOT, "dinov2_s").values()} \
            == {384}
        assert {len(v) for v in store.get_embeddings_for_shoot(SHOOT, "siglip2_b16").values()} \
            == {768}
        dng = photos["_NJS0103"]
        assert dng["preview_source_kind"] == dng["display_source_kind"] == "dng_embedded"
        assert _dims(settings.previews_dir / dng["preview_orig_key"]) == (1024, 683)
        model_key = dng["model_preview_key"]
        assert model_key and dng["model_source_kind"] == "dng_embedded"
        for p in photos.values():
            assert p["focus_crop_key"] is None and p["diagnostic_source_kind"] is None
            assert p["cull"] is None and p["tier"] is None
            assert p["tone_family"] == ("lr_dng" if p["stem"] == "_NJS0103" else "camera_arw")
            q = store.get_quality_metrics(p["id"])
            assert q["mean_prev"] is not None and len(q["saliency_grid_16x16"]) == 256
        assert store.get_quality_metrics(photos["_NJS0101"]["id"])["frame_cat"] == "portrait"
        assert store.get_quality_metrics(photos["_NJS0102"]["id"])["frame_cat"] == "landscape"

        # -- the same shoot as a cull job: each RAW read once, in rel_path order ------------
        s2 = runner.run_scan_job(store.create_job("scan", REL_DIR)["id"], REL_DIR)
        assert s2["status"] == "done" and s2["errors"] == [], s2
        assert libraw.calls == ["A", "B", "C"]                     # sorted by rel_path
        assert s2["diagnostic"]["ok"] == 3 and s2["previews_half_rendered"] == 1
        assert s2["ml"]["embedded"] == 0                            # vectors were current
        assert s2["crop_iqa"]["scored"] == 3

    after = _by_stem(store)
    dng2 = after["_NJS0103"]
    # decode once, emit both: the display track is now a 2048 px render of the half decode ...
    assert dng2["preview_source_kind"] == "half_rendered" == dng2["display_source_kind"]
    assert _dims(settings.previews_dir / dng2["preview_orig_key"]) == (2048, 1365)
    # ... while the model track still is the embedded preview
    assert dng2["model_preview_key"] == model_key and dng2["model_source_kind"] == "dng_embedded"
    for p in after.values():
        assert p["diagnostic_source_kind"] == "libraw_half" and p["raw_health"] == "ok"
        assert _dims(settings.previews_dir / p["focus_crop_key"]) == (768, 768)
        assert p["cull"] is not None and p["tier"] in {t.value for t in CullTier}
    arw = after["_NJS0101"]
    assert arw["preview_source_kind"] == "raw_native"
    assert _dims(settings.previews_dir / arw["preview_orig_key"]) == (1616, 1080)
    assert after["_NJS0101"]["exif_summary"] == {"shutter_s": None, "f_number": 1.8, "iso": 400,
                                                 "focal_35mm": None,
                                                 "camera_model": "ILCE-7RM3"}


# ---------------------------------------------------------------------------
# the full cull through the API
# ---------------------------------------------------------------------------

def _cull_shoot_files(settings, libraw: FakeLibRaw) -> FakeExif:
    """Portrait burst P1-P4 (one embedded preview, so DINOv2 sees one shot): P1 sharp, P2
    sharp with closed eyes, P3 misfocused (eyes and crop soft), P4 a touch softer than P1;
    M1 a lone slow-shutter frame with directional blur; C a truncated RAW."""
    day = settings.media_root / REL_DIR
    portrait = tinted(textured(1080, 1616, seed=31), 0)
    for stem, tag in (("_NJS0201", "P1"), ("_NJS0202", "P2"), ("_NJS0203", "P3"),
                      ("_NJS0204", "P4")):
        write_raw(day / f"{stem}.ARW", tag, portrait)
    write_raw(day / "_NJS0301.ARW", "M1", tinted(textured(1080, 1616, seed=32), 2))
    write_raw(day / "_NJS0401.ARW", "C", tinted(textured(1080, 1616, seed=33), 1),
              truncate=True)

    sharp, sharp2 = textured(1200, 1800, seed=1), textured(1200, 1800, seed=5)
    libraw.register("P1", sharp, [face(1, eye=6.0, blink=0.1)])
    libraw.register("P2", sharp2, [face(2, eye=6.0, blink=0.9)])
    libraw.register("P3", pillbox(sharp), [face(3, eye=3.0, blink=0.1)])
    libraw.register("P4", lower_contrast(sharp, 0.9), [face(4, eye=5.9, blink=0.1)])
    libraw.register("M1", motion_blur(textured(1200, 1800, seed=6)))

    portrait_exif = {"shutter_s": 1 / 250, "focal_35mm": 85.0}
    return FakeExif({
        "_NJS0201": {"capture_epoch": T0, **portrait_exif},
        "_NJS0202": {"capture_epoch": T0 + 1, **portrait_exif},
        "_NJS0203": {"capture_epoch": T0 + 2, **portrait_exif},
        "_NJS0204": {"capture_epoch": T0 + 3, **portrait_exif},
        "_NJS0301": {"capture_epoch": T0 + 600, "shutter_s": 1 / 8, "focal_35mm": 85.0},
        "_NJS0401": {"capture_epoch": T0 + 1200, **portrait_exif},
    })


def test_full_cull_recull_and_search_through_the_api(settings, ml, libraw):
    exif = _cull_shoot_files(settings, libraw)
    store, broker = InMemoryM0Store(), InMemoryJobBroker()
    app = create_server_app(settings, store=store, broker=broker, ml_client=ml)
    with TestClient(app) as client, IngestAndCacheJobRunner(
            settings, store, broker, exif_pool=exif, ml_client=ml) as runner:
        # -- 1. the cull job, from the manual trigger --------------------------------------
        r = client.post("/api/v1/jobs/scan", json={"target_dir": REL_DIR, "mode": "cull"})
        assert r.status_code == 202, r.text
        assert r.json()["mode"] == "cull"
        assert client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()["mode"] == "cull"
        summary = _work_one(runner, broker)
        assert summary["status"] == "done" and summary["errors"] == [], summary
        assert summary["diagnostic"] | {"errors": []} == {
            "ran": 6, "ok": 5, "corrupt_raw": 1, "unsupported_raw": 0, "failed": 0,
            "bytes_read": summary["diagnostic"]["bytes_read"], "errors": []}
        assert summary["ml"]["embedded"] == 6 and summary["crop_iqa"]["scored"] == 5
        assert sorted(libraw.calls) == ["C", "M1", "P1", "P2", "P3", "P4"]
        assert all(t.startswith("rawselect-half") for t in libraw.threads)
        assert summary["cull"][SHOOT]["photos"] == 6
        decode_calls = len(libraw.calls)

        photos = {p["stem"]: p for p in client.get(
            "/api/v1/photos", params={"shoot": SHOOT}).json()["items"]}
        p1, p2, p3, p4 = (photos[f"_NJS020{i}"] for i in range(1, 5))
        m1, corrupt = photos["_NJS0301"], photos["_NJS0401"]
        debug = {k: (v["tier"], v["reasons"], store.get_quality_metrics(v["id"]))
                 for k, v in photos.items()}

        # one portrait scene for the burst, the lone frames in scenes of their own
        assert len({p["scene_id"] for p in (p1, p2, p3, p4)}) == 1, debug
        assert p1["scene_category"] == "portrait" and m1["scene_category"] == "landscape"
        assert m1["scene_id"] != p1["scene_id"] != corrupt["scene_id"]

        # misfocused sibling: a hard, deletable reject, its 1:1 crop streams from the cache
        assert p3["tier"] == "reject_hard" and p3["deletable"], debug
        assert "misfocus_subject" in p3["reasons"]
        assert p3["cull"]["tier"] == "reject_hard" and p3["cull"]["stars"] == 1
        crop = client.get(f"/api/v1/photos/{p3['id']}/focus-crop")
        assert crop.status_code == 200 and crop.headers["content-type"] == "image/jpeg"
        assert _image(crop.content).size == (768, 768)
        assert client.get(f"/api/v1/photos/{p3['id']}/focus-crop",
                          headers={"If-None-Match": crop.headers["etag"]}).status_code == 304
        # the sharp sibling stays, and is the best of the near-duplicates
        assert p1["tier"] == "keep" and not p1["deletable"], debug
        assert p1["group_id"] is not None and p1["group_id"] == p4["group_id"]
        assert p4["tier"] == "reject_dup" and p4["reasons"] == ["worse_in_group"], debug
        # closed eyes while the same face has them open in the burst
        assert p2["tier"] == "reject_hard" and p2["reasons"] == ["eyes_closed"], debug
        assert p2["main_face"]["blink_score"] == pytest.approx(0.9)
        assert p2["main_face"]["bbox_norm"] == pytest.approx([0.40, 0.30, 0.10, 0.15])
        # a lone slow-shutter frame with directional blur
        assert m1["tier"] == "reject_hard" and m1["deletable"], debug
        assert m1["reasons"] == ["motion_blur"]
        assert m1["exif_summary"]["shutter_s"] == pytest.approx(1 / 8)
        # the truncated RAW: flagged, never auto-deleted, no crop
        assert corrupt["raw_health"] == "corrupt_raw" == corrupt["diagnostic_source_kind"]
        assert corrupt["tier"] == "review_suspect" and not corrupt["deletable"]
        assert corrupt["reasons"] == ["corrupt_raw"] and corrupt["focus_crop_key"] is None
        assert corrupt["preview_orig_key"] is not None          # the embedded preview is fine
        assert [p["stem"] for p in client.get(
            "/api/v1/photos", params={"deletable": True}).json()["items"]] == [
                "_NJS0202", "_NJS0203", "_NJS0204", "_NJS0301"]

        # -- 2. ignore_eyes: the shoot is re-culled from stored metrics, no decode ----------
        opts = client.get(f"/api/v1/shoots/{SHOOT}/options").json()
        assert opts["ignore_eyes"] is False and opts["options"] == {}
        t0 = time.perf_counter()
        r = client.post(f"/api/v1/shoots/{SHOOT}/options", json={"ignore_eyes": True})
        api_ms = (time.perf_counter() - t0) * 1000
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ignore_eyes"] is True and body["options"] == {"ignore_eyes": "true"}
        assert body["recull_ms"] < 50, body
        assert body["counts"]["photos"] == 6
        assert len(libraw.calls) == decode_calls
        p2_after = client.get(f"/api/v1/photos/{p2['id']}").json()
        assert p2_after["tier"] != "reject_hard" and "eyes_closed" not in p2_after["reasons"]
        assert client.get(f"/api/v1/shoots/{SHOOT}/options").json()["ignore_eyes"] is True
        t0 = time.perf_counter()
        recull_shoot(store, SHOOT)
        assert (time.perf_counter() - t0) * 1000 < 50
        assert api_ms < 2000

        # -- 3. the user says the burst is documentary: no near-duplicate rejects -----------
        r = client.post(f"/api/v1/shoots/{SHOOT}/scenes/{p1['scene_id']}/category",
                        json={"category": "documentary"})
        assert r.status_code == 200, r.text
        assert r.json()["photos"] == 4 and r.json()["recull_ms"] < 50
        burst = [client.get(f"/api/v1/photos/{p['id']}").json() for p in (p1, p2, p3, p4)]
        assert {b["scene_category"] for b in burst} == {"documentary"}
        assert all(b["category_manual"] and b["cull"]["category_manual"] for b in burst)
        assert all(b["group_id"] is None and "worse_in_group" not in b["reasons"]
                   for b in burst)
        assert [b["tier"] for b in burst] == ["keep", "keep", "reject_hard", "keep"]
        assert len(libraw.calls) == decode_calls
        # the manual category survives a re-cull, and bad input is refused
        recull_shoot(store, SHOOT)
        assert client.get(f"/api/v1/photos/{p4['id']}").json()["scene_category"] == \
            "documentary"
        assert client.post(f"/api/v1/shoots/{SHOOT}/scenes/scene-404/category",
                           json={"category": "landscape"}).status_code == 404
        assert client.post(f"/api/v1/shoots/{SHOOT}/scenes/{p1['scene_id']}/category",
                           json={"category": "food"}).status_code == 422
        assert client.post("/api/v1/shoots/nope/options",
                           json={"ignore_eyes": True}).status_code == 404

        # -- 4. semantic search -------------------------------------------------------------
        r = client.get("/api/v1/search", params={"q": "婚礼情侣合照"})
        assert r.status_code == 200, r.text
        hits = r.json()["items"]
        assert r.json()["model"] == "siglip2_b16" and len(hits) == 6
        assert {h["stem"] for h in hits[:4]} == {f"_NJS020{i}" for i in range(1, 5)}
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True) and scores[0] > 0.8 > scores[4]
        only = client.get("/api/v1/search", params={"q": "婚礼情侣合照", "tier": "reject_hard",
                                                    "limit": 2}).json()["items"]
        assert [h["stem"] for h in only] == ["_NJS0203", "_NJS0301"]
        assert client.get("/api/v1/search",
                          params={"q": "wedding", "category": "landscape"}).json()["items"][0][
            "stem"] == "_NJS0301"


def test_search_needs_rawselect_ml(settings):
    app = create_server_app(settings, store=InMemoryM0Store(), broker=InMemoryJobBroker())
    with TestClient(app) as client:
        r = client.get("/api/v1/search", params={"q": "sunset"})
        assert r.status_code == 503 and "rawselect-ml" in r.json()["detail"]


def test_cull_without_ml_client_still_diagnoses_and_culls(settings, libraw):
    exif = _cull_shoot_files(settings, libraw)
    store = InMemoryM0Store()
    with IngestAndCacheJobRunner(settings, store, InMemoryJobBroker(), exif_pool=exif) as runner:
        summary = runner.run_scan_job(store.create_job("scan", None)["id"])
    assert summary["status"] == "done" and summary["errors"] == [], summary
    assert summary["ml"]["skipped"] == summary["crop_iqa"]["skipped"] == "no ml_client"
    assert summary["diagnostic"]["ok"] == 5 and summary["diagnostic"]["corrupt_raw"] == 1
    photos = _by_stem(store)
    # no vectors means no same-shot siblings to compare with: the half metrics and crops are
    # there for a later re-cull, and what needs no comparison is already decided
    assert all(p["cull"] is not None for p in photos.values())
    assert photos["_NJS0401"]["tier"] == "review_suspect"
    assert photos["_NJS0401"]["reasons"] == ["corrupt_raw"]
    q = store.get_quality_metrics(photos["_NJS0203"]["id"])
    assert q.get("topiq_crop") is None and q["subject_mask_sharpness"] is not None
    assert photos["_NJS0203"]["focus_crop_key"] and photos["_NJS0203"]["main_face"]


# ---------------------------------------------------------------------------
# crop IQA overlapping the diagnostic pass
# ---------------------------------------------------------------------------

def test_diagnose_overlaps_crop_iqa_async_batches(settings, ml, libraw, monkeypatch):
    """The first full IQA_BATCH of crops is scored while the half decodes go on: the last two
    diagnoses wait for that call to start, so it provably begins before the pass ends. The
    remainder is scored by _crop_iqa_pass, and every store write stays on the job's thread."""
    batch = runner_mod.IQA_BATCH
    n = batch + 2
    day = settings.media_root / REL_DIR
    by_stem = {}
    for i in range(n):
        stem, tag = f"_NJS05{i:02d}", f"Q{i:02d}"
        write_raw(day / f"{stem}.ARW", tag, textured(540, 808, seed=100 + i))
        libraw.register(tag, textured(1200, 1800, seed=200 + i))
        by_stem[stem] = {"capture_epoch": T0 + 10.0 * i}
    exif = FakeExif(by_stem)
    settings.raw_decode_workers = 2
    store = InMemoryM0Store()

    main_tid = threading.get_ident()
    store_tids: set[int] = set()
    orig_save = store.save_quality_metrics

    def spy_save(*args, **kwargs):
        store_tids.add(threading.get_ident())
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(store, "save_quality_metrics", spy_save)

    lock = threading.Lock()
    iqa_started = threading.Event()
    batch_sizes: list[int] = []
    iqa_threads: list[str] = []
    diag_done_at_first_iqa: list[int] = []
    late_saw_iqa: list[bool] = []
    counts = {"started": 0, "finished": 0}
    orig_iqa = ml.infer_crop_blur_iqa

    def spy_iqa(crop_keys=None, *args, **kwargs):
        with lock:
            batch_sizes.append(len(crop_keys))
            iqa_threads.append(threading.current_thread().name)
            if not diag_done_at_first_iqa:
                diag_done_at_first_iqa.append(counts["finished"])
        iqa_started.set()
        return orig_iqa(crop_keys, *args, **kwargs)

    monkeypatch.setattr(ml, "infer_crop_blur_iqa", spy_iqa)

    with IngestAndCacheJobRunner(settings, store, InMemoryJobBroker(), exif_pool=exif,
                                 ml_client=ml) as runner:
        orig_diag = runner._diagnose_one

        def spy_diag(item, data, yunet, landmarker):
            with lock:
                counts["started"] += 1
                nth = counts["started"]
            out = orig_diag(item, data, yunet, landmarker)
            if nth > batch:                     # the last two: not before the batch is out
                saw = iqa_started.wait(timeout=2.0)
                with lock:
                    late_saw_iqa.append(saw)
            with lock:
                counts["finished"] += 1
            return out

        monkeypatch.setattr(runner, "_diagnose_one", spy_diag)
        summary = runner.run_scan_job(store.create_job("scan", REL_DIR)["id"], REL_DIR)

    assert summary["status"] == "done" and summary["errors"] == [], summary
    assert summary["diagnostic"]["ok"] == n
    assert summary["crop_iqa"]["scored"] == n and summary["crop_iqa"]["errors"] == []
    assert batch_sizes == [batch, 2]
    iqa_started_before_diag_end = bool(diag_done_at_first_iqa) and diag_done_at_first_iqa[0] < n
    assert iqa_started_before_diag_end and late_saw_iqa == [True, True]
    assert iqa_threads[0].startswith("rawselect-iqa-async")
    assert iqa_threads[1] == threading.current_thread().name       # the remainder: in line
    assert store_tids == {main_tid}
    photos = _by_stem(store)
    assert len(photos) == n
    for p in photos.values():
        assert store.get_quality_metrics(p["id"])["topiq_crop"] is not None, p["stem"]


def test_store_m2_round_trip_and_backend_guard():
    from rawselect.common import FileKind
    from rawselect.db.repos import EmbeddingBackendMismatchError
    from rawselect.ingest import LogicalPhotoGroup, ScannedFile
    store = InMemoryM0Store()
    group = LogicalPhotoGroup(shoot="s", rel_dir="s", stem="x")
    group.raw_files.append(ScannedFile("s", "x", "arw", "s/x.ARW", Path("/m/s/x.ARW"),
                                       FileKind.RAW_NATIVE, 10, 1.0))
    pid, _ = store.reconcile_scanned_group(group)
    store.save_embeddings("m", "1", "cuda_nvjpeg", 3, [(pid, [1.0, 0.0, 0.0])])
    with pytest.raises(EmbeddingBackendMismatchError):
        store.save_embeddings("m", "1", "cpu_cv2", 3, [(pid, [1.0, 0.0, 0.0])])
    with pytest.raises(ValueError):
        store.save_embeddings("m", "1", "cuda_nvjpeg", 4, [(pid, [1.0, 0.0, 0.0])])
    store.save_quality_metrics(pid, {"mean_prev": 120.0, "topiq_crop": float("nan"),
                                     "frame_cat": "portrait"})
    store.save_quality_metrics(pid, {"clip_hi_prev": 0.01})
    q = store.get_quality_metrics(pid)
    assert (q["mean_prev"], q["clip_hi_prev"], q["topiq_crop"], q["frame_cat"]) == (
        120.0, 0.01, None, "portrait")
    f = face(1, eye=5.0, blink=0.2)
    f.preview_face_mean, f.inner_clip_hi = 111.0, 0.02
    store.save_faces(pid, [f])
    (back,) = store.get_faces_for_shoot("s")[pid]
    assert back.thumb_gray == THUMB and back.eye_center_xy_norm == (0.45, 0.35)
    assert (back.preview_face_mean, back.inner_clip_hi, back.blink_score) == (111.0, 0.02, 0.2)
    store.save_photo_tracks(pid, raw_health="corrupt_raw")
    with pytest.raises(ValueError):
        store.save_photo_tracks(pid, shoot="elsewhere")
    with pytest.raises(ValueError):
        store.set_scene_manual_category("s", "scene-1", "food")
    assert store.get_photo(pid)["raw_health"] == "corrupt_raw"
    assert store.search_by_embedding("m", [0.0, 1.0, 0.0])[0]["score"] == pytest.approx(0.0)
    assert store.search_by_embedding("m", [1.0, 0.0]) == []      # other width: no match
    with pytest.raises(ValueError):
        store.create_job("scan", None, mode="fast")


def test_recull_preserves_aeb_bracket_via_stored_exif():
    from rawselect.common import FileKind
    from rawselect.ingest import LogicalPhotoGroup, ScannedFile

    store = InMemoryM0Store()
    shoot = "2026-10-19"
    spec = [
        ("aeb_lo", -2.0, 35.0, 0.62, 0.65, T0),
        ("aeb_mid", 0.0, 120.0, 0.88, 0.85, T0 + 0.3),
        ("aeb_hi", 2.0, 225.0, 0.65, 0.68, T0 + 0.6),
    ]
    pids: list[int] = []
    for i, (stem, ev, mean_v, topiq, arniqa, epoch) in enumerate(spec):
        group = LogicalPhotoGroup(shoot=shoot, rel_dir=f"2026/{shoot}", stem=stem)
        group.raw_files.append(
            ScannedFile(f"2026/{shoot}", stem, "arw", f"2026/{shoot}/{stem}.ARW",
                        Path(f"/m/2026/{shoot}/{stem}.ARW"), FileKind.RAW_NATIVE, 100, epoch))
        pid, _ = store.reconcile_scanned_group(group)
        pids.append(pid)
        store.save_exif(pid, ExtractedExif(
            colorspace=PreviewColorSpace.SRGB, capture_epoch=epoch,
            exposure_bias=ev, shutter_s=1 / 250, f_number=2.8, iso=100))
        store.save_photo_tracks(pid, raw_health="ok", diagnostic_source_kind="libraw_half",
                                tone_family="camera_arw")
        store.save_embeddings("dinov2_s", "1", "cpu_cv2", 3,
                              [(pid, [1.0, 0.01 * i, 0.0])])
        store.save_quality_metrics(pid, {
            "frame_cat": "portrait", "mean_prev": mean_v,
            "topiq_crop": topiq, "arniqa_crop": arniqa,
            "liqe_score": 4.0, "subject_mask_sharpness": 6.0,
            "directional_anisotropy": 0.2})
        f = face(i + 1, eye=6.0, blink=0.1)
        f.preview_face_mean = mean_v
        f.inner_clip_hi = 0.0
        store.save_faces(pid, [f])

    cull_rows = store.list_cull_frames(shoot)
    assert [r["exposure_bias"] for r in cull_rows] == [-2.0, 0.0, 2.0]
    assert all(r["shutter_s"] == pytest.approx(1 / 250) and r["f_number"] == 2.8
               and r["iso"] == 100 for r in cull_rows)

    decisions = recull_shoot(store, shoot)
    assert len(decisions) == 3
    for d in decisions:
        assert d.tier is CullTier.KEEP and not d.deletable
        assert "exposure_off" not in d.reasons
        assert "worse_in_group" not in d.reasons
