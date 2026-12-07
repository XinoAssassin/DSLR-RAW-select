"""HTTP client the worker uses to call rawselect-ml, remotely or in-process for tests."""
from __future__ import annotations

import base64
from collections.abc import Sequence
from typing import Any, Self

import httpx


class MlServiceError(RuntimeError):
    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(f"rawselect-ml returned {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


def _batch(keys: Sequence[str] | None, jpeg_blobs: Sequence[bytes] | None,
           flips: Sequence[int] | None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "keys": list(keys or []),
        "jpeg_b64": [base64.b64encode(b).decode("ascii") for b in (jpeg_blobs or [])],
    }
    if flips is not None:
        body["flips"] = [int(f) for f in flips]
    return body


class MlServiceClient:
    """Thin synchronous client. Build it from a base URL, or wrap an app in-process with
    MlServiceClient.for_app(app) (Starlette TestClient transport, no network)."""

    def __init__(self, base_url: str | None = None, *, timeout: float = 120.0,
                 http: httpx.Client | None = None) -> None:
        if http is None:
            if not base_url:
                raise ValueError("base_url or http is required")
            http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self._http = http

    @classmethod
    def for_app(cls, app: Any) -> MlServiceClient:
        from fastapi.testclient import TestClient
        return cls(http=TestClient(app))

    def _call(self, method: str, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        r = self._http.request(method, path, json=json)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise MlServiceError(r.status_code, detail)
        return r.json()

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/health")

    def probe(self) -> dict[str, Any]:
        return self._call("GET", "/probe")

    def status(self) -> dict[str, Any]:
        return self._call("GET", "/status")

    def unload(self) -> dict[str, Any]:
        return self._call("POST", "/unload")

    def decode_check(self, keys: Sequence[str] | None = None, *,
                     jpeg_blobs: Sequence[bytes] | None = None,
                     flips: Sequence[int] | None = None,
                     resize_long_side: int = 518) -> dict[str, Any]:
        body = _batch(keys, jpeg_blobs, flips)
        body["resize_long_side"] = resize_long_side
        return self._call("POST", "/v1/decode-check", body)

    def infer(self, model_key: str, keys: Sequence[str] | None = None, *,
              jpeg_blobs: Sequence[bytes] | None = None, flips: Sequence[int] | None = None,
              params: dict[str, Any] | None = None) -> dict[str, Any]:
        body = _batch(keys, jpeg_blobs, flips)
        body["params"] = dict(params or {})
        return self._call("POST", f"/v1/infer/{model_key}", body)

    def _infer_b64(self, model_key: str, keys: Sequence[str] | None,
                   jpegs_b64: Sequence[str] | None, flips: Sequence[int] | None,
                   params: dict[str, Any] | None) -> dict[str, Any]:
        body: dict[str, Any] = {"keys": list(keys or []), "jpeg_b64": list(jpegs_b64 or []),
                                "params": dict(params or {})}
        if flips is not None:
            body["flips"] = [int(f) for f in flips]
        return self._call("POST", f"/v1/infer/{model_key}", body)["result"]

    def infer_dinov2(self, preview_keys: list[str] | None = None,
                     inline_jpegs_b64: list[str] | None = None, *,
                     flips: Sequence[int] | None = None,
                     params: dict[str, Any] | None = None) -> dict[str, Any]:
        """dinov2_s result: items with a 384-d embedding, saliency_centroid [cx, cy] in 0..1
        and saliency_grid_16x16 (256 floats, row-major, 0..1)."""
        return self._infer_b64("dinov2_s", preview_keys, inline_jpegs_b64, flips, params)

    def infer_siglip2(self, preview_keys: list[str] | None = None,
                      inline_jpegs_b64: list[str] | None = None, *,
                      flips: Sequence[int] | None = None,
                      params: dict[str, Any] | None = None) -> dict[str, Any]:
        """siglip2_b16 result: items with a 768-d embedding, s_portrait / s_documentary /
        s_landscape (mean prompt similarity) and frame_cat."""
        return self._infer_b64("siglip2_b16", preview_keys, inline_jpegs_b64, flips, params)

    def infer_crop_blur_iqa(self, crop_keys: list[str] | None = None,
                            inline_jpegs_b64: list[str] | None = None, *,
                            params: dict[str, Any] | None = None) -> dict[str, Any]:
        """crop_blur_iqa result for 768x768 1:1 subject crops: topiq_crop, arniqa_crop,
        liqe_score (higher = sharper) and liqe_blur_prob per item."""
        return self._infer_b64("crop_blur_iqa", crop_keys, inline_jpegs_b64, None, params)

    def embed_text(self, queries: list[str], model: str = "siglip2_b16") -> list[list[float]]:
        """L2-normalised text vectors (zh or en) in the image embedding space of `model`."""
        r = self._call("POST", "/v1/embed-text", {"queries": list(queries), "model": model})
        return r["vectors"]

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
