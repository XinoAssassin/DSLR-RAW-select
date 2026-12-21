# Environment — verified working on this machine

> **Production `rawselect` stack (`backend/` + `web/`):** uses `backend/pyproject.toml` (`uv.lock`, `backend/.venv` locally, or `backend/Dockerfile.cpu` & `backend/Dockerfile.ml` in containers) — see [`docs/architecture.md`](docs/architecture.md) and [`README.md`](README.md). The root venv below is for the local research scripts in `tools/` and `experiments/`.

Recorded at the end of the exploratory session. Versions below were confirmed installed and
importable; `torch` was confirmed to actually run a CUDA matmul on the RTX 5080.

## Hardware

| Item | Value |
|---|---|
| CPU | AMD Ryzen 9 7950X3D — 16C / 32T |
| RAM | 48 GB DDR5-5600 (2 × 24 GB) |
| GPU | **NVIDIA RTX 5080, 16 GB** — Blackwell, compute capability **sm_120** |
| OS | Windows 11 Pro |
| Local D: | 7.2 TB, ~4.4 TB free, 1.5 GB/s read |

## Toolchain

| Tool | Version / path |
|---|---|
| Python | 3.12.10 — `C:\Users\phnjs\AppData\Local\Programs\Python\Python312` |
| uv | `...\Python312\Scripts\uv.exe` |
| ffmpeg | `T:\ffmpeg\ffmpeg.exe` |
| CUDA toolkit | v13.4 (`nvcc`) |
| GPU driver | 617.14, CUDA UMD 13.4 |

## Project venv — use this

The repo root is itself a venv (`python -m venv .`; `Lib/`, `Scripts/`, `share/` are gitignored).
Every script under `tools/` runs in it, GPU included. Verified 2026-10-14:

```
E:\Develop\DSLR-RAW-select\Scripts\python.exe   (Python 3.12.10)
torch 2.11.0+cu128 / torchvision 0.26.0+cu128   cuda=True, arch list includes sm_120, GPU matmul OK
rawpy 0.27.1   pyiqa 0.1.16   timm 1.0.30   scipy 1.18.1   scikit-learn 1.9.1
lightgbm 4.7.0   mediapipe 1.1.0   onnxruntime 1.31.0   numpy 2.5.4   Pillow 12.3.0
transformers 5.19.0 (CLIP for category.py)   accelerate 1.15.0
opencv 5.0.0     # FaceDetectorYN (YuNet) present; CascadeClassifier gone -- nothing here uses Haar
```

**nvJPEG** (GPU JPEG decoding, used by `rawscreener.py embed` and `category.py`) comes with the
cu128 torchvision wheel: `torchvision.io.decode_jpeg(..., device="cuda")` works here with no extra
package (verified 2026-10-31: 0.66 ms per 1616×1080 preview batched, vs 4.6 ms with cv2). A CPU-only
torch silently falls back to the cv2 path — and embeddings from the two paths must not be mixed in
one index (see tools/README.md, "GPU decoding").

### Model files the tools need (not in git)

| File | Used by | Where it comes from |
|---|---|---|
| `tmp/yunet.onnx` (233 KB) | `features.py` half/content, `cull.py` (faces) | `face_detection_yunet_2023mar.onnx` from https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet (also looked for in `%TEMP%`) |
| `tmp/face_landmarker.task` (3.8 MB) | `features.py content` (blink, gaze, pose) | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task |
| Keypoint R-CNN COCO_V1 (226 MB) | `features.py person` (shelved) | downloaded by torchvision on first use into `~/.cache/torch/hub/checkpoints/` |
| `openai/clip-vit-base-patch16` (1.2 GB) | `category.py` | Hugging Face hub on first run, no token |
| pyiqa weights (topiq_nr, musiq, nima, laion_aes, brisque) | `features.py iqa`, `rawscreener.py` | downloaded by pyiqa on first use into `~/.cache/torch/hub/` |

`tmp/` is gitignored: a fresh clone must fetch the first two files by hand before the `half`,
`content` and `person` stages run.

`imagehash` is not installed in the venv; `tools/weak_labels.py` treats it as optional.
`mediapipe` 1.1.0 has only the Tasks API (no `mp.solutions`); FaceLandmarker needs the
`face_landmarker.task` bundle.

## System Python packages (original exploratory environment)

The experiments in `experiments/` were run with the system interpreter below. It still works,
but it lacks lightgbm, mediapipe and onnxruntime; nothing under `tools/` should run on it.

```
torch==2.11.0+cu128
torchvision==0.26.0+cu128
numpy==2.5.2
rawpy==0.27.1
Pillow==12.3.0
opencv-python-headless==4.14.0.94     # the experiments used Haar; tools/ use YuNet and run on 5.0.0
scipy==1.18.1
pyiqa==0.1.16
timm==1.0.30
transformers==5.19.0
imagehash==4.3.2
scikit-learn==1.9.1
hdbscan==0.8.44
accelerate==1.15.0
sentencepiece==0.2.2
```

`onnxruntime` and `open_clip` were deliberately left out of the system Python; the venv has
`onnxruntime` (mediapipe needs it) and uses `transformers` for CLIP, not `open_clip`.

## Install commands

A plain `pip install torch` gives a **CPU-only** build on this machine (confirmed: it reported
`torch 2.14.1+cpu`, `cuda_available=False`). Install from the cu128 index instead:

```sh
uv pip install --system --force-reinstall torch torchvision \
    --index-url https://download.pytorch.org/whl/cu128

uv pip install --system rawpy pillow "opencv-python-headless<5" scipy \
    pyiqa timm transformers imagehash scikit-learn hdbscan accelerate sentencepiece
```

Those two lines are the historical system-Python install. For the project venv (what `tools/`
run on) use `requirements.txt` with the same cu128 index, no OpenCV pin:

```sh
Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
Scripts/python.exe -m pip install -r requirements.txt
```

## Verify the GPU actually works

```sh
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

Expect: `2.11.0+cu128 True ['sm_75','sm_80','sm_86','sm_90','sm_100','sm_120']`.
If `sm_120` is missing from the arch list, or `cuda.is_available()` is `False`, inference will fail
with `no kernel image is available for execution on the device`.

## Known traps, with the symptom each produces

| Trap | Symptom |
|---|---|
| CPU-only torch wheel | `cuda.is_available() == False`; everything silently runs on CPU |
| Torch built for cu121/cu124 | `no kernel image is available for execution on the device` |
| `opencv-python-headless` 5.x with Haar code | `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` — only `experiments/` use Haar; `tools/` use YuNet |
| Un-capped images fed to MUSIQ | `torch.OutOfMemoryError: Tried to allocate 39.01 GiB` (then spills to system RAM) |
| Default Windows console encoding | Chinese output prints as `????` / mojibake; set `PYTHONUTF8=1` |
| bash `/tmp` on this box | maps to `C:\Users\phnjs\AppData\Local\Temp` — keep paths explicit |

Guard rail used in the experiments, keep using it:

```python
import torch
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.80, 0)   # fail loudly, don't swap
    torch.cuda.empty_cache()
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
```

## Model cache

Hugging Face / pyiqa weights land in `C:\Users\phnjs\.cache\torch\hub\`. Already downloaded:
`musiq_koniq_ckpt`, `brisque_svm_weights`, plus whatever `topiq_nr` / `nima` / `clipiqa` pulled.
The YuNet face model used in EXP 5 is a standalone 233 KB ONNX file.
`tools/category.py` pulls `openai/clip-vit-base-patch16` from the Hugging Face hub on first run
(1.2 GB under `C:\Users\phnjs\.cache\huggingface\hub\`); no token needed. The YuNet and
mediapipe files live in the gitignored `tmp/` — see "Model files the tools need" above.
