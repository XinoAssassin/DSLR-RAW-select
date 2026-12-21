"""Production model handlers for rawselect-ml: the M1 winners (docs/benchmarks.md §0, §2.3, §3).

  dinov2_s       vit_small_patch14_dinov2.lvd142m (timm, fp32): burst / near-duplicate embedding
                 plus the last-block CLS attention saliency that centres the 768 px subject crop
                 on faceless frames (M1-B) and feeds dino_roi_lap_p90 on the CPU worker
  siglip2_b16    google/siglip2-base-patch16-384 (transformers, fp16 on CUDA): scene routing with
                 the portrait_aware prompts and mean aggregation (M1-C), zh/en text queries
  crop_blur_iqa  TOPIQ-NR + ARNIQA + LIQE-mix (pyiqa) on 768x768 1:1 subject crops only: on whole
                 frames capped to 1024 px they score misfocus backwards (AUC 0.31-0.39, M1-B)

Every handler is loaded through GpuModelManager, so exactly one of the three is resident; the IQA
trio is one stage. Each handler is built from a backend loader, so tests can swap in stubs.
Heavy imports (torch, timm, transformers, pyiqa) happen inside the loaders.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from fastapi import HTTPException

from .app import InferContext, InferenceHandler, register_inference_handler
from .gpu_manager import lanczos4_resize_gpu

if TYPE_CHECKING:
    import torch

DINOV2_S = "dinov2_s"
SIGLIP2_B16 = "siglip2_b16"
CROP_BLUR_IQA = "crop_blur_iqa"
BUILTIN_MODEL_KEYS = (DINOV2_S, SIGLIP2_B16, CROP_BLUR_IQA)

DINOV2_TIMM_NAME = "vit_small_patch14_dinov2.lvd142m"
DINOV2_VERSION = "1"
DINOV2_INPUT = 518                       # HANDOVER §8.12 / M1-C: cv2-exact Lanczos4 to 518x518
DINOV2_DIM = 384
SALIENCY_GRID = 16
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

SIGLIP2_HF_NAME = "google/siglip2-base-patch16-384"
SIGLIP2_VERSION = "1"
SIGLIP2_DIM = 768
SIGLIP2_TEXT_MAX_LENGTH = 64             # SigLIP was trained on lowercased, 64-token text

CROP_BLUR_IQA_VERSION = "1"
CROP_SIZE = 768
IQA_MIN_SIDE = 224                       # LIQE asserts a short side >= 224
# pyiqa metric -> result field; all three are higher = better (sharper / cleaner)
IQA_METRICS = {"topiq_nr": "topiq_crop", "arniqa": "arniqa_crop", "liqe_mix": "liqe_score"}

SCENE_CATEGORIES = ("portrait", "documentary", "landscape")
# benchmarks/m1c_siglip2_scene.py PROMPTS["portrait_aware"], verbatim (M1-C winner with mean)
PORTRAIT_AWARE_PROMPTS: dict[str, list[str]] = {
    "portrait": ["a portrait photo of a person posing", "a portrait photo of a woman",
                 "a portrait photo of a man", "a close-up portrait of a person",
                 "a couple posing together for a photo", "a wedding photo of a bride and groom",
                 "an engagement photo of a couple", "a cosplayer posing for a photo",
                 "an environmental portrait of a person outdoors",
                 "a fashion photo shoot of a model"],
    "documentary": ["people on a stage at an event", "a speaker giving a talk on stage",
                    "a street photograph of people", "a candid documentary photo of an event",
                    "a large group photo of many people", "a photo of a crowd",
                    "an audience at a conference", "a still life photo of an object",
                    "a photo of food on a table"],
    "landscape": ["a landscape photograph", "a photo of the sea", "a seascape with waves",
                  "a photo of mountains", "a photo of a forest",
                  "a photo of the night sky with stars", "a photo of a sunset",
                  "a cityscape photo", "a city at night with lights"],
}


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _item_names(ctx: InferContext) -> list[str]:
    req = ctx.request
    return list(req.keys) or [f"inline[{i}]" for i in range(len(req.jpeg_b64))]


def _batch_size(ctx: InferContext, default: int) -> int:
    try:
        n = int(ctx.request.params.get("batch_size", default))
    except (TypeError, ValueError):
        raise HTTPException(400, "params.batch_size must be an integer") from None
    if n < 1:
        raise HTTPException(400, "params.batch_size must be >= 1")
    return n


def _chunks(n: int, size: int) -> Iterator[range]:
    for start in range(0, n, size):
        yield range(start, min(start + size, n))


def _vec(t: Any) -> list[float]:
    return [float(v) for v in t.detach().float().cpu().numpy().ravel()]


def saliency_summary(sal: np.ndarray, grid: int = SALIENCY_GRID,
                     ) -> tuple[list[float], list[float]]:
    """Patch saliency map (any HxW) -> (focal_peak, grid x grid mask).

    The map is clipped at its 98th percentile and smoothed (register-less DINOv2 parks a few
    outlier tokens in the background). focal_peak = [cx, cy] in 0..1 of the oriented frame:
    the local weighted peak of a crop-scale smoothed map (never the global mean of a bimodal
    mask, which lands in empty air between two subjects or under an arch). The mask is the
    smoothed map area-resized to grid x grid and min-max scaled to 0..1, row-major; the worker
    thresholds it at its own 70th percentile to get the foreground for dino_roi_lap_p90. A flat
    map gives the frame centre and an all-zero mask."""
    import cv2
    s = np.asarray(sal, np.float32)
    if s.ndim != 2 or s.size == 0:
        raise ValueError(f"expected a 2-D saliency map, got shape {s.shape}")
    s = np.minimum(s, np.percentile(s, 98))
    s = cv2.GaussianBlur(s, (0, 0), 1.0)
    gh, gw = s.shape
    small = cv2.resize(s, (grid, grid), interpolation=cv2.INTER_AREA)
    lo, hi = float(small.min()), float(small.max())
    flat = hi - lo <= 1e-6 * max(abs(hi), 1e-12)
    if flat:
        return [0.5, 0.5], [0.0] * (grid * grid)
    small = (small - lo) / (hi - lo)
    # Peak-mode localisation at ~768 px crop footprint scale (~18% of image short side)
    peak_sigma = max(1.5, min(gh, gw) * 0.08)
    s_peak = cv2.GaussianBlur(s, (0, 0), peak_sigma)
    py, px = np.unravel_index(int(np.argmax(s_peak)), s_peak.shape)
    rad = max(1, min(gh, gw) // 16)
    y0, y1 = max(0, py - rad), min(gh, py + rad + 1)
    x0, x1 = max(0, px - rad), min(gw, px + rad + 1)
    patch = np.maximum(s_peak[y0:y1, x0:x1] - float(s_peak.min()), 0.0)
    if float(patch.sum()) <= 1e-12:
        centroid = [round((px + 0.5) / gw, 5), round((py + 0.5) / gh, 5)]
    else:
        ys, xs = np.mgrid[y0:y1, x0:x1]
        cx = float(((xs + 0.5) * patch).sum() / patch.sum()) / gw
        cy = float(((ys + 0.5) * patch).sum() / patch.sum()) / gh
        centroid = [round(min(max(cx, 0.0), 1.0), 5), round(min(max(cy, 0.0), 1.0), 5)]
    return centroid, [round(float(v), 4) for v in small.ravel()]


# ---------------------------------------------------------------------------
# dinov2_s
# ---------------------------------------------------------------------------

class DinoBackend(Protocol):
    dim: int
    method: str                          # "cls_attention" | "patch_norm"

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ImageNet-normalised (N, 3, 518, 518) -> (embeddings (N, dim), saliency (N, gh, gw))."""
        ...


class TimmDinoBackend:
    """timm DINOv2-S. The embedding is model(x) (the CLS token, M1-C's production path); the
    saliency is the last block's head-averaged CLS-to-patch attention, recomputed from that
    block's input as in M1-B, falling back to the patch-feature norm if the timm layout moves."""

    def __init__(self, device: str) -> None:
        import timm
        self.device = device
        self.model = timm.create_model(DINOV2_TIMM_NAME, pretrained=True, num_classes=0)
        self.model = self.model.to(device).eval()
        self.dim = int(self.model.num_features)
        self.method = "cls_attention"
        self._block_input: torch.Tensor | None = None
        self.model.blocks[-1].attn.register_forward_pre_hook(self._capture)

    def _capture(self, _module: Any, args: tuple[Any, ...]) -> None:
        self._block_input = args[0]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        import torch
        m = self.model
        with torch.inference_mode():
            feats = m.forward_features(x)
            emb = m.forward_head(feats)
            npre = m.num_prefix_tokens
            gh, gw = x.shape[-2] // 14, x.shape[-1] // 14
            sal = None
            if self.method == "cls_attention":
                try:
                    attn, t = m.blocks[-1].attn, self._block_input
                    b, n, c = t.shape
                    qkv = attn.qkv(t).reshape(b, n, 3, attn.num_heads, c // attn.num_heads)
                    q, k = qkv.permute(2, 0, 3, 1, 4)[:2]
                    q, k = attn.q_norm(q), attn.k_norm(k)
                    a = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1)
                    sal = a[:, :, 0, npre:].mean(1)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    self.method = "patch_norm"
            if sal is None:
                sal = feats[:, npre:].norm(dim=-1)
            self._block_input = None
        return emb.float(), sal.float().reshape(-1, gh, gw)


@dataclass
class DinoRunner:
    backend: DinoBackend
    device: str

    def infer(self, ctx: InferContext) -> dict[str, Any]:
        import torch
        imgs, backend_tag = ctx.decode()
        mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        items = []
        names = _item_names(ctx)
        for idx in _chunks(len(imgs), _batch_size(ctx, 32)):
            x = torch.stack([lanczos4_resize_gpu(imgs[i], DINOV2_INPUT, DINOV2_INPUT)
                             for i in idx]).to(self.device)
            for i in idx:
                imgs[i] = None                     # free decoded frames as the batch advances
            emb, sal = self.backend.forward((x - mean) / std)
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
            sal_np = sal.float().cpu().numpy()
            for j, i in enumerate(idx):
                centroid, grid = saliency_summary(sal_np[j])
                items.append({"key": names[i], "embedding": _vec(emb[j]),
                              "saliency_centroid": centroid, "saliency_grid_16x16": grid})
        return {"model": DINOV2_S, "version": DINOV2_VERSION, "backend": backend_tag,
                "dim": self.backend.dim, "saliency_method": self.backend.method,
                "items": items}


def dinov2_handler(load_backend: Callable[[str], DinoBackend] = TimmDinoBackend,
                   ) -> InferenceHandler:
    return InferenceHandler(
        load=lambda device: DinoRunner(load_backend(device), device),
        infer=lambda runner, ctx: runner.infer(ctx),
        version=DINOV2_VERSION)


# ---------------------------------------------------------------------------
# siglip2_b16
# ---------------------------------------------------------------------------

class SiglipBackend(Protocol):
    dim: int

    def encode_images(self, imgs: list[torch.Tensor]) -> torch.Tensor:
        """uint8 RGB CHW tensors -> (N, dim) image features (not yet normalised)."""
        ...

    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Strings -> (N, dim) text features (not yet normalised)."""
        ...


def _pooled(out: Any) -> Any:
    return getattr(out, "pooler_output", out)        # transformers 5 returns an output object


class HfSiglip2Backend:
    """transformers SigLIP 2, bf16 on Ampere+ CUDA (fp32 otherwise; fp16 overflows >65504 to NaN
    in SigLIP 2's text encoder). Images go through the model's own image processor on the decoded
    tensors, text is lowercased and padded to 64 tokens: M1-C's path."""

    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor
        self.device = device
        if device.startswith("cuda") and torch.cuda.is_bf16_supported():
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float32
        # the local HF cache first: a plain from_pretrained asks huggingface.co on every reload;
        # only the first load (nothing cached yet, OSError) goes online
        try:
            self.model = AutoModel.from_pretrained(SIGLIP2_HF_NAME, dtype=self.dtype,
                                                   local_files_only=True)
        except OSError:
            self.model = AutoModel.from_pretrained(SIGLIP2_HF_NAME, dtype=self.dtype)
        self.model = self.model.to(device).eval()
        try:
            self.proc = AutoProcessor.from_pretrained(SIGLIP2_HF_NAME, local_files_only=True)
        except OSError:
            self.proc = AutoProcessor.from_pretrained(SIGLIP2_HF_NAME)
        self.dim = int(self.model.config.vision_config.hidden_size)

    def encode_images(self, imgs: list[torch.Tensor]) -> torch.Tensor:
        import torch
        px = self.proc.image_processor(images=imgs, return_tensors="pt",
                                       device=self.device)["pixel_values"]
        with torch.inference_mode():
            f = _pooled(self.model.get_image_features(
                pixel_values=px.to(self.device, self.dtype)))
        return f.float()

    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        import torch
        t = self.proc(text=[s.lower() for s in texts], padding="max_length",
                      max_length=SIGLIP2_TEXT_MAX_LENGTH, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            f = _pooled(self.model.get_text_features(**t.to(self.device)))
        return f.float()


class SiglipRunner:
    """Caches the normalised portrait_aware prompt embeddings once per load."""

    def __init__(self, backend: SiglipBackend) -> None:
        import torch
        self.backend = backend
        self.prompts = {c: torch.nn.functional.normalize(
            backend.encode_texts(PORTRAIT_AWARE_PROMPTS[c]).float(), dim=-1)
            for c in SCENE_CATEGORIES}

    def embed_text(self, queries: list[str]) -> list[list[float]]:
        import torch
        f = torch.nn.functional.normalize(self.backend.encode_texts(list(queries)).float(),
                                          dim=-1)
        return [_vec(v) for v in f]

    def infer(self, ctx: InferContext) -> dict[str, Any]:
        import torch
        imgs, backend_tag = ctx.decode()
        names = _item_names(ctx)
        items = []
        for idx in _chunks(len(imgs), _batch_size(ctx, 32)):
            batch = [imgs[i] for i in idx]
            for i in idx:
                imgs[i] = None
            emb = torch.nn.functional.normalize(self.backend.encode_images(batch).float(),
                                                dim=-1)
            del batch
            # mean over each category's prompts (M1-C: beats max on couples without drift)
            scores = torch.stack([(emb @ self.prompts[c].to(emb.device).T).mean(1)
                                  for c in SCENE_CATEGORIES], 1).cpu()
            for j, i in enumerate(idx):
                s = [float(v) for v in scores[j]]
                item: dict[str, Any] = {"key": names[i], "embedding": _vec(emb[j])}
                item.update({f"s_{c}": round(v, 6) for c, v in zip(SCENE_CATEGORIES, s,
                                                                   strict=True)})
                item["frame_cat"] = SCENE_CATEGORIES[int(np.argmax(s))]
                items.append(item)
        return {"model": SIGLIP2_B16, "version": SIGLIP2_VERSION, "backend": backend_tag,
                "dim": self.backend.dim, "aggregation": "mean", "prompts": "portrait_aware",
                "items": items}


def siglip2_handler(load_backend: Callable[[str], SiglipBackend] = HfSiglip2Backend,
                    ) -> InferenceHandler:
    return InferenceHandler(
        load=lambda device: SiglipRunner(load_backend(device)),
        infer=lambda runner, ctx: runner.infer(ctx),
        embed_text=lambda runner, queries: runner.embed_text(queries),
        version=SIGLIP2_VERSION)


# ---------------------------------------------------------------------------
# crop_blur_iqa
# ---------------------------------------------------------------------------

class IqaBackend(Protocol):
    def score(self, x: torch.Tensor) -> dict[str, list[float | None]]:
        """float (N, 3, H, W) in 0..1 -> {result field: N scores}. Fields: topiq_crop,
        arniqa_crop, liqe_score and liqe_blur_prob (None when LIQE has no distortion head)."""
        ...


def liqe_blur_prob(net: Any, x: torch.Tensor) -> list[float] | None:
    """P(distortion == blur) per image from LIQE-mix's quality x scene x distortion head, with
    LIQE's own eval-mode patch sampling; M1-B's liqe_blur_prob, batched. None without mtl."""
    import torch
    from pyiqa.archs import liqe_arch as la
    if not getattr(net, "mtl", False):
        return None
    bs = x.size(0)
    x = (x - net.default_mean.to(x)) / net.default_std.to(x)
    x = x.unfold(2, 224, net.step).unfold(3, 224, net.step).permute(0, 2, 3, 1, 4, 5)
    x = x.reshape(bs, -1, 3, 224, 224)
    n = min(x.size(1), net.num_patch)
    x = x[:, (torch.arange(n) * max(1, x.size(1) // n)).long().to(x.device)]
    feats = net.clip_model.encode_image(x.reshape(bs * n, 3, 224, 224), pos_embedding=True)
    feats = feats / feats.norm(dim=1, keepdim=True)
    logits = net.clip_model.logit_scale.exp() * feats @ net.text_features.to(x).t()
    p = torch.softmax(logits.view(bs, n, -1).mean(1), dim=1)
    p = p.view(bs, len(la.qualitys), len(la.scenes), len(la.dists_map)).sum((1, 2))
    return [float(v) for v in p[:, la.dists_map.index("blur")]]


class PyiqaCropBackend:
    """TOPIQ-NR, ARNIQA and LIQE-mix resident together as one stage (each < 1 GB at 768 px)."""

    def __init__(self, device: str) -> None:
        import pyiqa
        self.metrics = {}
        for name in IQA_METRICS:
            m = pyiqa.create_metric(name, device=device, as_loss=False)
            m.eval()
            if m.lower_better:
                raise RuntimeError(f"pyiqa {name} is lower-better; the result fields assume not")
            self.metrics[name] = m

    def score(self, x: torch.Tensor) -> dict[str, list[float | None]]:
        import torch
        out: dict[str, list[float | None]] = {}
        with torch.inference_mode():
            for name, field in IQA_METRICS.items():
                out[field] = [float(v) for v in self.metrics[name](x).flatten()]
            bp = liqe_blur_prob(self.metrics["liqe_mix"].net, x)
        out["liqe_blur_prob"] = bp if bp is not None else [None] * x.size(0)
        return out


@dataclass
class CropIqaRunner:
    backend: IqaBackend
    device: str

    def infer(self, ctx: InferContext) -> dict[str, Any]:
        import torch
        imgs, backend_tag = ctx.decode()
        names = _item_names(ctx)
        shapes, too_small = [], []
        for i, im in enumerate(imgs):
            shapes.append([int(im.shape[-2]), int(im.shape[-1])])
            imgs[i] = ctx.cap_for_iqa(im)          # crops are 768 px; never feed a full frame
            if min(imgs[i].shape[-2:]) < IQA_MIN_SIDE:
                too_small.append(i)
        if too_small:
            raise HTTPException(422, f"crops at {too_small} are smaller than "
                                     f"{IQA_MIN_SIDE} px on the short side")
        by_shape: dict[tuple[int, int], list[int]] = {}
        for i, im in enumerate(imgs):
            by_shape.setdefault((int(im.shape[-2]), int(im.shape[-1])), []).append(i)
        results: list[dict[str, Any] | None] = [None] * len(imgs)
        size = _batch_size(ctx, 8)
        for idx_all in by_shape.values():
            for part in _chunks(len(idx_all), size):
                idx = [idx_all[k] for k in part]
                x = torch.stack([imgs[i] for i in idx]).to(self.device).float().div_(255.0)
                for i in idx:
                    imgs[i] = None
                scores = self.backend.score(x)
                for j, i in enumerate(idx):
                    results[i] = {"key": names[i], "input_hw": shapes[i],
                                  "scored_hw": [int(x.shape[-2]), int(x.shape[-1])],
                                  **{f: (None if v[j] is None else round(float(v[j]), 6))
                                     for f, v in scores.items()}}
                del x
        return {"model": CROP_BLUR_IQA, "version": CROP_BLUR_IQA_VERSION,
                "backend": backend_tag, "metrics": dict(IQA_METRICS),
                "higher_is_sharper": ["topiq_crop", "arniqa_crop", "liqe_score"],
                "items": results}


def crop_blur_iqa_handler(load_backend: Callable[[str], IqaBackend] = PyiqaCropBackend,
                          ) -> InferenceHandler:
    return InferenceHandler(
        load=lambda device: CropIqaRunner(load_backend(device), device),
        infer=lambda runner, ctx: runner.infer(ctx),
        version=CROP_BLUR_IQA_VERSION)


# ---------------------------------------------------------------------------

def builtin_handlers() -> dict[str, InferenceHandler]:
    return {DINOV2_S: dinov2_handler(), SIGLIP2_B16: siglip2_handler(),
            CROP_BLUR_IQA: crop_blur_iqa_handler()}


def register_builtin_models(
        register_fn: Callable[[str, InferenceHandler], None] = register_inference_handler,
) -> list[str]:
    """Register dinov2_s, siglip2_b16 and crop_blur_iqa with register_fn (process-wide by
    default). Nothing is loaded here: GpuModelManager loads each on its first request."""
    handlers = builtin_handlers()
    for key, handler in handlers.items():
        register_fn(key, handler)
    return list(handlers)
