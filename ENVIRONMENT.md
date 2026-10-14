# Environment — verified working on this machine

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

## Python packages (installed, verified)

```
torch==2.11.0+cu128
torchvision==0.26.0+cu128
numpy==2.5.2
rawpy==0.27.1
Pillow==12.3.0
opencv-python-headless==4.14.0.94     # MUST be <5, see below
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

**Deliberately not installed:** `onnxruntime`, `open_clip` — add them only when a chosen model
actually needs them.

## Install commands

A plain `pip install torch` gives a **CPU-only** build on this machine (confirmed: it reported
`torch 2.14.1+cpu`, `cuda_available=False`). Install from the cu128 index instead:

```sh
uv pip install --system --force-reinstall torch torchvision \
    --index-url https://download.pytorch.org/whl/cu128

uv pip install --system rawpy pillow "opencv-python-headless<5" scipy \
    pyiqa timm transformers imagehash scikit-learn hdbscan accelerate sentencepiece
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
| `opencv-python-headless` 5.x | `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` |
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
