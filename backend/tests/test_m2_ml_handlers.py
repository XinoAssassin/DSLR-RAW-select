"""Tests for rawselect.ml_service.models: the dinov2_s, siglip2_b16 and crop_blur_iqa handlers.

The unit tests swap stub backends into the real handlers (no weights, CPU or GPU). The smoke test
at the bottom runs the real models when CUDA and the cached HF / pyiqa weights are present (the
RTX 5080 workstation) and skips otherwise."""
from __future__ import annotations

import ast
import base64
import dataclasses
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from rawselect.common import Settings
from rawselect.ml_service import (
    ALL_RESIDENT_GROUP,
    BACKEND_CPU,
    BACKEND_NVJPEG,
    BUILTIN_MODEL_KEYS,
    CROP_BLUR_IQA,
    DINOV2_S,
    PORTRAIT_AWARE_PROMPTS,
    SCENE_CATEGORIES,
    SIGLIP2_B16,
    WIDE_CO_RESIDENT_GROUP,
    GpuModelManager,
    InferenceHandler,
    MlServiceClient,
    MlServiceError,
    builtin_handlers,
    create_ml_app,
    crop_blur_iqa_handler,
    dinov2_handler,
    register_builtin_models,
    register_inference_handler,
    saliency_summary,
    select_ml_residency_policy,
    siglip2_handler,
    unregister_inference_handler,
)
from rawselect.ml_service.models import SIGLIP2_HF_NAME, HfSiglip2Backend

HAS_CUDA = torch.cuda.is_available()
REPO = Path(__file__).resolve().parents[2]
EXPECTED_BACKEND = BACKEND_NVJPEG if HAS_CUDA else BACKEND_CPU


def _jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def _b64(rgb: np.ndarray) -> str:
    return base64.b64encode(_jpeg(rgb)).decode("ascii")


def _textured(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Gradients, a hard-edged block, a checkerboard and noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (w + h) * 255], axis=-1)
    img[h // 4: h // 2, w // 3: w // 2] = (250, 10, 40)
    img[(yy.astype(int) // 16 + xx.astype(int) // 16) % 2 == 0, 1] *= 0.5
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _bright_corner(h: int, w: int) -> np.ndarray:
    """Dark frame, bright top-left block of ~1/3 of the area: big enough to be the whole top-30%
    saliency mask under a brightness-saliency stub (smaller, and p70 ties with the background)."""
    img = np.full((h, w, 3), 20, np.uint8)
    img[: h * 6 // 10, : w * 56 // 100] = 240
    return img


def _app(tmp_path: Path, handlers: dict[str, InferenceHandler] | None = None,
         register_builtins: bool = True):
    previews = tmp_path / "previews"
    previews.mkdir(exist_ok=True)
    mgr = GpuModelManager()
    app = create_ml_app(Settings(previews_dir=previews), manager=mgr, allow_inline_jpeg=True,
                        handlers=handlers, register_builtins=register_builtins)
    return app, mgr, MlServiceClient.for_app(app), previews


# ===========================================================================
# stub backends
# ===========================================================================

class StubDino:
    """Saliency = the mean brightness of each 14 px patch, so it follows the image content."""
    dim = 384
    method = "stub"

    def __init__(self, device: str) -> None:
        self.device = device
        self.inputs: list[tuple[int, ...]] = []

    def forward(self, x):
        self.inputs.append(tuple(x.shape))
        sal = torch.nn.functional.avg_pool2d(x.mean(1, keepdim=True), 14)[:, 0]
        emb = torch.cat([x.mean((2, 3)), torch.ones(x.shape[0], self.dim - 3, device=x.device)],
                        1)
        return emb, sal


def _onehot(i: int, dim: int = 768) -> torch.Tensor:
    v = torch.zeros(dim)
    v[i] = 1.0
    return v


class StubSiglip:
    """Category prompts point at axis 0/1/2 plus a per-prompt offset axis; an image points at the
    axis of its dominant channel (red -> portrait, green -> documentary, blue -> landscape)."""
    dim = 768

    def __init__(self, device: str) -> None:
        self.device = device
        self.text_calls: list[list[str]] = []

    def encode_texts(self, texts):
        self.text_calls.append(list(texts))
        out = []
        for t in texts:
            v = torch.zeros(self.dim)
            for c, cat in enumerate(SCENE_CATEGORIES):
                if t in PORTRAIT_AWARE_PROMPTS[cat]:
                    v = _onehot(c) * 2.0 + _onehot(3 + PORTRAIT_AWARE_PROMPTS[cat].index(t))
                    break
            else:
                v = _onehot(100 + sum(map(ord, t)) % 600) * 3.0
            out.append(v)
        return torch.stack(out).to(self.device)

    def encode_images(self, imgs):
        return torch.stack([_onehot(int(im.float().mean((1, 2)).argmax())) * 5.0
                            for im in imgs]).to(self.device)


class StubIqa:
    def __init__(self, device: str, blur_head: bool = True) -> None:
        self.device = device
        self.blur_head = blur_head
        self.batches: list[tuple[int, ...]] = []

    def score(self, x):
        self.batches.append(tuple(x.shape))
        assert x.dtype == torch.float32 and 0.0 <= float(x.min()) <= float(x.max()) <= 1.0
        sharp = [float(v) for v in x.std((1, 2, 3))]
        return {"topiq_crop": sharp, "arniqa_crop": [s / 2 for s in sharp],
                "liqe_score": [1 + 4 * s for s in sharp],
                "liqe_blur_prob": [1 - s for s in sharp] if self.blur_head
                else [None] * x.shape[0]}


def _stub_handlers(record: dict) -> dict[str, InferenceHandler]:
    def keep(key, cls):
        def load(device):
            record[key] = cls(device)
            return record[key]
        return load
    return {DINOV2_S: dinov2_handler(keep(DINOV2_S, StubDino)),
            SIGLIP2_B16: siglip2_handler(keep(SIGLIP2_B16, StubSiglip)),
            CROP_BLUR_IQA: crop_blur_iqa_handler(keep(CROP_BLUR_IQA, StubIqa))}


@pytest.fixture
def stubbed(tmp_path):
    record: dict = {}
    app, mgr, client, previews = _app(tmp_path, _stub_handlers(record))
    with client:
        yield app, mgr, client, previews, record
    mgr.unload_all()


# ===========================================================================
# prompts and saliency post-processing
# ===========================================================================

def test_portrait_aware_prompts_are_the_m1c_winners_verbatim():
    src = (REPO / "benchmarks" / "m1c_siglip2_scene.py").read_text(encoding="utf-8")
    prompts = None
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PROMPTS"
                                                for t in node.targets):
            prompts = ast.literal_eval(node.value)
    assert prompts is not None
    assert PORTRAIT_AWARE_PROMPTS == prompts["portrait_aware"]
    assert tuple(PORTRAIT_AWARE_PROMPTS) == SCENE_CATEGORIES == (
        "portrait", "documentary", "landscape")
    assert [len(v) for v in PORTRAIT_AWARE_PROMPTS.values()] == [10, 9, 9]
    flat = [p for v in PORTRAIT_AWARE_PROMPTS.values() for p in v]
    assert len(set(flat)) == len(flat) and all(p == p.lower().strip() for p in flat)
    assert "a wedding photo of a bride and groom" in PORTRAIT_AWARE_PROMPTS["portrait"]


def test_saliency_summary_centroid_and_grid_normalisation():
    sal = np.full((37, 37), 0.01, np.float32)
    sal[4:10, 26:33] = 1.0                       # top-right blob
    centroid, grid = saliency_summary(sal)
    cx, cy = centroid
    assert 0.65 < cx < 0.95 and 0.05 < cy < 0.35
    assert len(grid) == 256 and min(grid) == 0.0 and max(grid) == 1.0
    g = np.array(grid).reshape(16, 16)
    assert np.unravel_index(g.argmax(), g.shape)[1] >= 8   # hot cells sit on the right
    assert g[:8, 8:].mean() > g[8:, :8].mean()

    centroid, grid = saliency_summary(np.ones((37, 37), np.float32))
    assert centroid == [0.5, 0.5] and grid == [0.0] * 256
    # a lone outlier token (register-less DINOv2) is clipped at p98, not followed
    sal = np.full((37, 37), 0.01, np.float32)
    sal[30:36, 2:8] = 1.0
    sal[1, 35] = 1e6
    cx, cy = saliency_summary(sal)[0]
    assert cx < 0.35 and cy > 0.65
    # bimodal map: peak lands on one of the two subjects, not in the empty space between them
    bimodal = np.full((37, 37), 0.01, np.float32)
    bimodal[15:22, 2:9] = 0.9
    bimodal[15:22, 28:35] = 1.0
    cx, cy = saliency_summary(bimodal)[0]
    assert cx > 0.70 and 0.35 < cy < 0.65
    with pytest.raises(ValueError):
        saliency_summary(np.ones(5, np.float32))


# ===========================================================================
# registration
# ===========================================================================

def test_builtins_are_registered_lazily_and_listed_apart(tmp_path):
    app, mgr, client, _ = _app(tmp_path)
    with client:
        st = client.status()
        assert st["builtin_models"] == sorted(BUILTIN_MODEL_KEYS)
        assert st["models"] == [] and st["active_model"] is None and mgr.load_count == 0
        rt = app.state.runtime
        assert all(rt.handler_for(k) is not None for k in BUILTIN_MODEL_KEYS)
    _, _, client, _ = _app(tmp_path, register_builtins=False)
    with client:
        assert client.status()["builtin_models"] == []
        with pytest.raises(MlServiceError) as ei:
            client.infer_dinov2(inline_jpegs_b64=[_b64(_textured(64, 64))])
        assert ei.value.status_code == 404


def test_register_builtin_models_helper_and_precedence(tmp_path):
    got: dict[str, InferenceHandler] = {}
    keys = register_builtin_models(lambda k, h: got.__setitem__(k, h))
    assert keys == list(BUILTIN_MODEL_KEYS) == list(got)
    assert all(isinstance(h, InferenceHandler) for h in got.values())
    assert got[SIGLIP2_B16].embed_text is not None and got[DINOV2_S].embed_text is None
    assert {h.version for h in got.values()} == {"1"}
    assert set(builtin_handlers()) == set(BUILTIN_MODEL_KEYS)

    # a process-wide handler with a builtin key wins over the builtin
    app, _, client, _ = _app(tmp_path)
    stub = dinov2_handler(StubDino)
    register_inference_handler(DINOV2_S, stub)
    try:
        assert app.state.runtime.handler_for(DINOV2_S) is stub
        r = client.infer_dinov2(inline_jpegs_b64=[_b64(_textured(64, 96))])
        assert r["saliency_method"] == "stub"
        assert client.status()["models"] == [DINOV2_S]
    finally:
        unregister_inference_handler(DINOV2_S)
        client.close()
    assert app.state.runtime.handler_for(DINOV2_S) is not stub


# ===========================================================================
# dinov2_s
# ===========================================================================

def test_dinov2_schema_normalisation_and_saliency_follows_content(stubbed):
    _, mgr, client, previews, record = stubbed
    (previews / "s1").mkdir()
    (previews / "s1" / "a.jpg").write_bytes(_jpeg(_bright_corner(1080, 1616)))
    r = client.infer_dinov2(["s1/a.jpg", "s1/a.jpg"], flips=[0, 3])
    assert {k: r[k] for k in ("model", "version", "backend", "dim")} == {
        "model": "dinov2_s", "version": "1", "backend": EXPECTED_BACKEND, "dim": 384}
    assert record[DINOV2_S].inputs == [(2, 3, 518, 518)]
    a, b = r["items"]
    assert a["key"] == "s1/a.jpg" and set(a) == {"key", "embedding", "saliency_centroid",
                                                 "saliency_grid_16x16"}
    for it in r["items"]:
        assert len(it["embedding"]) == 384
        assert abs(np.linalg.norm(it["embedding"]) - 1.0) < 1e-5
        assert len(it["saliency_grid_16x16"]) == 256
        assert min(it["saliency_grid_16x16"]) == 0.0 and max(it["saliency_grid_16x16"]) == 1.0
        assert all(0.0 <= v <= 1.0 for v in it["saliency_centroid"])
    assert a["saliency_centroid"][0] < 0.4 and a["saliency_centroid"][1] < 0.4
    assert b["saliency_centroid"][0] > 0.6 and b["saliency_centroid"][1] > 0.6   # flip 3: 180°
    ga = np.array(a["saliency_grid_16x16"]).reshape(16, 16)
    assert ga[:6, :6].mean() > 0.9 and ga[10:, 10:].mean() < 0.1
    assert mgr.active_model == DINOV2_S


def test_dinov2_micro_batches(stubbed):
    _, _, client, _, record = stubbed
    imgs = [_b64(_textured(120, 180, s)) for s in range(5)]
    r = client.infer_dinov2(inline_jpegs_b64=imgs, params={"batch_size": 2})
    assert [it["key"] for it in r["items"]] == [f"inline[{i}]" for i in range(5)]
    assert [s[0] for s in record[DINOV2_S].inputs] == [2, 2, 1]
    with pytest.raises(MlServiceError) as ei:
        client.infer_dinov2(inline_jpegs_b64=imgs, params={"batch_size": 0})
    assert ei.value.status_code == 400


# ===========================================================================
# siglip2_b16 and /v1/embed-text
# ===========================================================================

def test_siglip2_scene_scores_mean_aggregation_and_frame_cat(stubbed):
    _, _, client, _, record = stubbed
    red, green, blue = ([np.full((96, 128, 3), 10, np.uint8) for _ in range(3)])
    red[..., 0], green[..., 1], blue[..., 2] = 230, 230, 230
    r = client.infer_siglip2(inline_jpegs_b64=[_b64(red), _b64(green), _b64(blue)])
    assert {k: r[k] for k in ("model", "version", "backend", "dim", "aggregation", "prompts")} \
        == {"model": "siglip2_b16", "version": "1", "backend": EXPECTED_BACKEND, "dim": 768,
            "aggregation": "mean", "prompts": "portrait_aware"}
    assert [it["frame_cat"] for it in r["items"]] == list(SCENE_CATEGORIES)
    it = r["items"][0]
    assert set(it) == {"key", "embedding", "s_portrait", "s_documentary", "s_landscape",
                       "frame_cat"}
    assert len(it["embedding"]) == 768 and abs(np.linalg.norm(it["embedding"]) - 1) < 1e-5
    # every portrait prompt is (2 e0 + e_k) / sqrt(5): the mean similarity is 2 / sqrt(5)
    assert it["s_portrait"] == pytest.approx(2 / 5 ** 0.5, abs=1e-5)
    assert it["s_documentary"] == pytest.approx(0.0, abs=1e-6)
    # the prompt embeddings are encoded once per load, not per request
    stub = record[SIGLIP2_B16]
    assert stub.text_calls == [PORTRAIT_AWARE_PROMPTS[c] for c in SCENE_CATEGORIES]
    client.infer_siglip2(inline_jpegs_b64=[_b64(red)])
    assert len(stub.text_calls) == 3


def test_embed_text_endpoint_and_client(stubbed):
    _, mgr, client, _, record = stubbed
    queries = ["婚礼情侣合照", "a wedding photo of a couple", "a wedding photo of a couple"]
    vecs = client.embed_text(queries)
    assert len(vecs) == 3 and all(len(v) == 768 for v in vecs)
    assert all(abs(np.linalg.norm(v) - 1.0) < 1e-5 for v in vecs)
    assert vecs[1] == vecs[2] and vecs[0] != vecs[1]
    assert record[SIGLIP2_B16].text_calls[-1] == queries     # Chinese arrives intact
    assert mgr.active_model == SIGLIP2_B16

    raw = client._call("POST", "/v1/embed-text", {"queries": ["日落海景"]})
    assert set(raw) == {"model", "version", "dim", "vectors"}
    assert (raw["model"], raw["version"], raw["dim"]) == ("siglip2_b16", "1", 768)

    for body, status in [({"queries": []}, 422), ({"queries": ["x"], "model": "musiq"}, 404),
                         ({"queries": ["x"], "model": "dinov2_s"}, 400),
                         ({"queries": ["x"] * 257}, 422)]:
        with pytest.raises(MlServiceError) as ei:
            client._call("POST", "/v1/embed-text", body)
        assert ei.value.status_code == status, body


# ===========================================================================
# crop_blur_iqa
# ===========================================================================

def test_crop_blur_iqa_scores_crops_and_caps_oversized_input(stubbed):
    _, _, client, previews, record = stubbed
    (previews / "crops").mkdir()
    crop = _textured(768, 768)
    (previews / "crops" / "a.jpg").write_bytes(_jpeg(crop))
    (previews / "crops" / "b.jpg").write_bytes(_jpeg(cv2.GaussianBlur(crop, (0, 0), 4)))
    (previews / "crops" / "big.jpg").write_bytes(_jpeg(_textured(2048, 2048, 1)))
    r = client.infer_crop_blur_iqa(["crops/a.jpg", "crops/b.jpg", "crops/big.jpg"])
    assert {k: r[k] for k in ("model", "version", "backend")} == {
        "model": "crop_blur_iqa", "version": "1", "backend": EXPECTED_BACKEND}
    assert r["metrics"] == {"topiq_nr": "topiq_crop", "arniqa": "arniqa_crop",
                            "liqe_mix": "liqe_score"}
    a, b, big = r["items"]
    assert set(a) == {"key", "input_hw", "scored_hw", "topiq_crop", "arniqa_crop", "liqe_score",
                      "liqe_blur_prob"}
    assert a["input_hw"] == a["scored_hw"] == [768, 768]
    assert big["input_hw"] == [2048, 2048] and big["scored_hw"] == [1024, 1024]
    assert a["topiq_crop"] > b["topiq_crop"] and a["liqe_blur_prob"] < b["liqe_blur_prob"]
    # one batch per input shape, never a whole frame above the 1024 px IQA cap
    assert sorted(record[CROP_BLUR_IQA].batches) == [(1, 3, 1024, 1024), (2, 3, 768, 768)]


def test_crop_blur_iqa_batching_rejects_tiny_crops_and_passes_missing_blur_head(tmp_path):
    handlers = {CROP_BLUR_IQA: crop_blur_iqa_handler(lambda d: StubIqa(d, blur_head=False))}
    _, _, client, _ = _app(tmp_path, handlers)
    with client:
        crops = [_b64(_textured(768, 768, s)) for s in range(3)]
        r = client.infer_crop_blur_iqa(inline_jpegs_b64=crops, params={"batch_size": 2})
        assert [it["key"] for it in r["items"]] == ["inline[0]", "inline[1]", "inline[2]"]
        assert all(it["liqe_blur_prob"] is None for it in r["items"])
        with pytest.raises(MlServiceError) as ei:
            client.infer_crop_blur_iqa(inline_jpegs_b64=[crops[0], _b64(_textured(160, 400))])
        assert ei.value.status_code == 422 and "[1]" in str(ei.value.detail)


# ===========================================================================
# residency, CUDA OOM retry, idle unload
# ===========================================================================

def test_residency_policy_keeps_all_three_on_an_8gb_card():
    assert select_ml_residency_policy(7.65, "auto") == ("all_resident", (ALL_RESIDENT_GROUP,))
    assert select_ml_residency_policy(6.0, "auto") == (
        "wide_co_resident", (WIDE_CO_RESIDENT_GROUP,))
    assert select_ml_residency_policy(4.0, "auto") == ("single", ())


class OutOfMemoryError(RuntimeError):
    """Named like torch.cuda.OutOfMemoryError, which run_held matches by type name."""


def _oom_app(tmp_path: Path, oom_when):
    """dinov2_s loads a plain object; crop_blur_iqa raises OutOfMemoryError while
    oom_when(manager, call_number) is true."""
    mgr = GpuModelManager(co_resident_groups=(ALL_RESIDENT_GROUP,))
    calls: list[tuple[str, ...]] = []

    def crop_infer(model, ctx):
        calls.append(mgr.resident_models)
        if oom_when(mgr, len(calls)):
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return {"ok": True}

    handlers = {DINOV2_S: InferenceHandler(load=lambda d: object(),
                                           infer=lambda m, ctx: {"ok": True}),
                CROP_BLUR_IQA: InferenceHandler(load=lambda d: object(), infer=crop_infer)}
    app = create_ml_app(Settings(previews_dir=tmp_path), manager=mgr, handlers=handlers,
                        register_builtins=False)
    return mgr, MlServiceClient.for_app(app), calls


def test_cuda_oom_evicts_co_resident_models_and_retries_once(tmp_path):
    mgr, client, calls = _oom_app(tmp_path, lambda m, n: DINOV2_S in m.resident_models)
    with client:
        client.infer(DINOV2_S)
        r = client.infer(CROP_BLUR_IQA)
        assert r["result"] == {"ok": True}
        assert calls == [(DINOV2_S, CROP_BLUR_IQA), (CROP_BLUR_IQA,)]
        st = client.status()
        assert st["resident_models"] == [CROP_BLUR_IQA] and st["active_model"] == CROP_BLUR_IQA
        assert mgr.load_count == 2 and mgr.unload_count == 1      # crop IQA was kept, not reloaded


def test_cuda_oom_on_the_retry_unloads_everything_and_returns_503(tmp_path):
    mgr, client, calls = _oom_app(tmp_path, lambda m, n: True)
    with client:
        client.infer(DINOV2_S)
        with pytest.raises(MlServiceError) as ei:
            client.infer(CROP_BLUR_IQA)
        assert ei.value.status_code == 503 and "out of GPU memory" in str(ei.value.detail)
        assert len(calls) == 2                                    # one retry, no more
        assert client.status()["resident_models"] == [] and mgr.unload_count == 2


def test_cuda_oom_with_nothing_to_evict_unloads_and_returns_503(tmp_path):
    mgr, client, calls = _oom_app(tmp_path, lambda m, n: True)
    with client:
        with pytest.raises(MlServiceError) as ei:
            client.infer(CROP_BLUR_IQA)
        assert ei.value.status_code == 503
        assert len(calls) == 1                                    # alone already: no retry
        assert client.status()["resident_models"] == [] and mgr.unload_count == 1


def test_other_errors_are_not_retried(tmp_path):
    mgr = GpuModelManager()
    calls = []

    def boom(model, ctx):
        calls.append(1)
        raise ValueError("bad input")

    handlers = {DINOV2_S: InferenceHandler(load=lambda d: object(), infer=boom)}
    app = create_ml_app(Settings(previews_dir=tmp_path), manager=mgr, handlers=handlers,
                        register_builtins=False)
    with MlServiceClient.for_app(app) as client:
        with pytest.raises(MlServiceError) as ei:
            client.infer(DINOV2_S)
        assert ei.value.status_code == 500 and len(calls) == 1
        assert client.status()["resident_models"] == [DINOV2_S]


def test_idle_watchdog_unloads_models_after_ml_idle_unload_s(tmp_path):
    mgr = GpuModelManager()
    handler = InferenceHandler(load=lambda d: object(), infer=lambda m, ctx: {"ok": True})
    app = create_ml_app(Settings(previews_dir=tmp_path, ml_idle_unload_s=0.15), manager=mgr,
                        handlers={DINOV2_S: handler}, register_builtins=False)
    # MlServiceClient.for_app does not enter the TestClient, so the lifespan would not run
    with TestClient(app) as tc:
        client = MlServiceClient(http=tc)
        st = client.status()
        assert st["idle_unload_s"] == 0.15 and st["idle_seconds"] is None
        client.infer(DINOV2_S)
        st = client.status()
        assert st["resident_models"] == [DINOV2_S]
        assert isinstance(st["idle_seconds"], float) and st["idle_seconds"] < 0.15

        # held models are never idle, however long the inference runs
        with mgr.use(DINOV2_S, handler.load):
            assert mgr.idle_seconds() == 0.0
            assert mgr.unload_if_idle(0.01) == ()
            time.sleep(0.35)
            assert mgr.resident_models == (DINOV2_S,)
        t0 = time.monotonic()
        while mgr.resident_models and time.monotonic() - t0 < 1.0:
            time.sleep(0.02)
        waited = time.monotonic() - t0
        assert mgr.resident_models == ()
        assert 0.1 <= waited < 1.0, waited                        # idle_s + one tick, ~0.2 s
        st = client.status()
        assert st["resident_models"] == [] and st["unload_count"] == 1
        assert st["idle_seconds"] is None and st["active_model"] is None
    assert mgr.unload_if_idle(0) == () and mgr.idle_seconds() is None


# ===========================================================================
# SigLIP 2 loads from the local HF cache first
# ===========================================================================

class _FakeHfModel:
    config = SimpleNamespace(vision_config=SimpleNamespace(hidden_size=768))

    def to(self, device):
        return self

    def eval(self):
        return self


def _fake_from_pretrained(calls: list, cached: bool, make):
    def from_pretrained(name, **kwargs):
        calls.append((name, kwargs))
        if kwargs.get("local_files_only") and not cached:
            raise OSError(f"{name} is not in the local cache")
        return make()
    return from_pretrained


@pytest.mark.parametrize("cached", [True, False])
def test_siglip2_backend_tries_the_local_hf_cache_first(monkeypatch, cached):
    import transformers
    model_calls: list = []
    proc_calls: list = []
    proc = object()
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained",
                        _fake_from_pretrained(model_calls, cached, _FakeHfModel))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained",
                        _fake_from_pretrained(proc_calls, cached, lambda: proc))
    be = HfSiglip2Backend("cpu")
    assert be.dtype == torch.float32 and be.dim == 768 and be.proc is proc
    local_model = (SIGLIP2_HF_NAME, {"dtype": torch.float32, "local_files_only": True})
    local_proc = (SIGLIP2_HF_NAME, {"local_files_only": True})
    if cached:
        assert model_calls == [local_model] and proc_calls == [local_proc]
    else:
        assert model_calls == [local_model, (SIGLIP2_HF_NAME, {"dtype": torch.float32})]
        assert proc_calls == [local_proc, (SIGLIP2_HF_NAME, {})]


def test_siglip2_backend_does_not_swallow_other_load_errors(monkeypatch):
    import transformers

    def broken(name, **kwargs):
        raise ValueError("corrupt config")

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", broken)
    with pytest.raises(ValueError, match="corrupt config"):
        HfSiglip2Backend("cpu")


# ===========================================================================
# real models (RTX 5080 workstation)
# ===========================================================================

def _weights_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        from torch.hub import get_dir
    except ImportError:
        return False
    hf = [("google/siglip2-base-patch16-384", "model.safetensors"),
          ("timm/vit_small_patch14_dinov2.lvd142m", "model.safetensors")]
    if not all(isinstance(try_to_load_from_cache(r, f), str) for r, f in hf):
        return False
    pyiqa_dir = Path(get_dir()) / "pyiqa"
    return all((pyiqa_dir / f).exists() for f in ("liqe_mix.pt", "cfanet_nr_koniq_res50-"
                                                  "9a73138b.pth"))


real_models = pytest.mark.skipif(
    not (HAS_CUDA and _weights_cached()) or bool(os.environ.get("RAWSELECT_SKIP_GPU_SMOKE")),
    reason="needs CUDA and cached SigLIP2 / DINOv2 / pyiqa weights")


@real_models
def test_real_models_smoke_one_resident_at_a_time(tmp_path):
    gc_base = torch.cuda.memory_allocated()
    alloc_at_load: dict[str, float] = {}

    def recording(key, handler):
        def load(device):
            alloc_at_load[key] = (torch.cuda.memory_allocated() - gc_base) / 2**20
            return handler.load(device)
        return dataclasses.replace(handler, load=load)

    handlers = {k: recording(k, h) for k, h in builtin_handlers().items()}
    app, mgr, client, previews = _app(tmp_path, handlers)
    frames = [_b64(_textured(1080, 1616)), _b64(_bright_corner(1616, 1080))]
    (previews / "crops").mkdir()
    crop = _textured(768, 768, 2)
    (previews / "crops" / "sharp.jpg").write_bytes(_jpeg(crop))
    (previews / "crops" / "blur.jpg").write_bytes(_jpeg(cv2.GaussianBlur(crop, (0, 0), 3.0)))
    resident: dict[str, float] = {}
    with client:
        d = client.infer_dinov2(inline_jpegs_b64=frames)
        resident[DINOV2_S] = client.status()["vram_allocated_mib"]
        assert d["backend"] == BACKEND_NVJPEG and d["dim"] == 384
        assert d["saliency_method"] == "cls_attention"
        for it in d["items"]:
            assert len(it["embedding"]) == 384
            assert abs(np.linalg.norm(it["embedding"]) - 1) < 1e-4
            assert len(it["saliency_grid_16x16"]) == 256
            assert all(0 <= v <= 1 for v in it["saliency_centroid"])

        s = client.infer_siglip2(inline_jpegs_b64=frames)
        resident[SIGLIP2_B16] = client.status()["vram_allocated_mib"]
        assert s["dim"] == 768
        for it in s["items"]:
            assert abs(np.linalg.norm(it["embedding"]) - 1) < 1e-3
            assert it["frame_cat"] in SCENE_CATEGORIES
            assert all(np.isfinite(it[f"s_{c}"]) for c in SCENE_CATEGORIES)
        q = np.array(client.embed_text(["婚礼情侣合照", "a wedding photo of a couple",
                                        "a photo of mountains"]))
        assert q.shape == (3, 768) and np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3)
        assert q[0] @ q[1] > q[0] @ q[2]         # zh lands next to its en meaning
        assert mgr.load_count == 2               # embed-text reused the resident SigLIP2

        c = client.infer_crop_blur_iqa(["crops/sharp.jpg", "crops/blur.jpg"])
        resident[CROP_BLUR_IQA] = client.status()["vram_allocated_mib"]
        sharp, blur = c["items"]
        for it in c["items"]:
            assert all(np.isfinite(it[f]) for f in ("topiq_crop", "arniqa_crop", "liqe_score"))
            assert 0 <= it["liqe_blur_prob"] <= 1
        assert sharp["topiq_crop"] > blur["topiq_crop"]
        assert sharp["liqe_blur_prob"] < blur["liqe_blur_prob"]

        assert mgr.load_count == 3 and mgr.unload_count == 2
        assert client.unload()["unloaded"] == CROP_BLUR_IQA
    after = (torch.cuda.memory_allocated() - gc_base) / 2**20
    # the previous model was gone before each load; only lanczos matrices (lru_cache) remain
    assert set(alloc_at_load) == set(BUILTIN_MODEL_KEYS)
    assert all(v < 64 for v in alloc_at_load.values()), alloc_at_load
    assert after < 64, after
    assert resident[CROP_BLUR_IQA] < 1800, resident   # IQA trio well inside 0.8 x 8 GB
    assert all(v < 2048 for v in resident.values()), resident
