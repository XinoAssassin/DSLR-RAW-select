# Project instructions — DSLR-RAW-select

Screen DSLR (Sony A7R3) RAW libraries with CV / IQA / embedding / VLM models.

## Start here

**Read [`HANDOVER.md`](HANDOVER.md) before doing anything.** It holds every measurement taken so
far, the experiment log, the environment gotchas, and the concrete next steps. `README.md` is the
short index.

## Current phase

The pipeline in `tools/` is built and runs end to end (see `tools/README.md`). The working tool
is **`cull.py` + `category.py` + `viewer.py`**: rapid initial screening, not precise ranking.
Portrait scenes get the full cull (near-duplicate groups, suggested deletes, model stars);
documentary and landscape scenes only get out-of-focus marks. The learned taste ranker
(`activelearn.py`) is **shelved** — it did not beat a single IQA score on the random test set —
and the personal score in the viewer stays hidden until it does. See `HANDOVER.md` §7–8.
Keep the docs current: measurements → `HANDOVER.md`, tool usage → `tools/README.md`, packages →
`ENVIRONMENT.md`; each doc update is its own commit.

Data rules: labels come from the Lightroom catalog and `D:\GoogleDrive\Lightroom_Output` only —
**do not use `P:\Immich`** (user decision). Never write to `D:\Pictures`, `P:\` or the catalog.

Do not re-derive conclusions that are already measured. In particular, re-read these before
proposing an architecture, because they overturn the intuitive design:

- The embedded RAW preview is good for **ranking and grouping** (IQA ρ vs full 0.75–0.92; burst
  grouping AUC 0.978) but **blind to slight misfocus** (no response below ~2 full-res px of blur)
  and it **shifts absolute scores** — mostly on Lightroom-DNG previews (BRISQUE 1.84× DNG, 1.05× ARW).
- Therefore: cheap preview pass for everything, real `rawpy` decode only for the shortlist.
- The user's Lightroom catalog has **no ratings** (50,139 of 50,173 unrated). Labels are thin:
  183 pairwise decisions from the (shelved) loop, the user's exports/edits (`weak_labels.py`),
  and from now on the user's marks in the viewer (`personal.py`). None of it is a clean held-out
  set — the 41 random test pairs were also used to choose the quality score and the delete margin.
- **Features are frozen** until the label count supports more: ~60 columns vs 183 decided pairs
  (2026-10-14). Add a feature only if `activelearn.py curve` shows held-out accuracy move.
- The viewer never writes to image files, sidecars or Lightroom: marks live in the index only.
- The numbers above are n=426 (31 shoots); HANDOVER §8 has the details.

## Conventions

- **Python scripts must use UTF-8 encoding.** Pass `encoding="utf-8"` explicitly to every
  `open()` / `json.load()` / `json.dump()` / `Path.read_text()`. Save new `.py` files as UTF-8.
- **Call `sys.stdout.reconfigure(encoding="utf-8")` at the top of any script that prints**, and/or
  run with `PYTHONUTF8=1`. This is a Windows box whose default console encoding is GBK/cp936;
  Chinese output is otherwise mojibake and measurements get misread.
- Write throwaway scripts and caches under `%TEMP%`, not in the repo. Keep the repo to source
  and small JSON results.
- Do not commit the rendered PNG datasets — they are regenerable in ~3 minutes via
  `experiments/build.py`.
- **One change, one commit.** Each logical change (a bug fix, a doc correction, a new stage,
  a config tweak) gets its own commit as soon as it is done. Do not batch unrelated changes,
  and do not leave finished work uncommitted. Stage files explicitly and check `git status`
  before committing; `tmp/`, the in-repo venv and renders are gitignored and must stay out.
- Keep conclusions honest about sample size. `HANDOVER.md` §1–5 were measured on **24 images**
  and §8.1 re-measured them at n=426 (31 shoots); the culling and category numbers (§8.5–8.9) come
  from 3,651 frames of 7 shoots in one year and were tuned on the same data. Label anything
  derived from a small n, or evaluated in-sample, as provisional.

## Environment (this machine — verified working)

See [`ENVIRONMENT.md`](ENVIRONMENT.md) for the pinned versions and the exact install command.

**Interpreter: the repo-root venv, `E:\Develop\DSLR-RAW-select\Scripts\python.exe`.** It has the
cu128 torch build and every dependency of `tools/`. Install new packages into it, not into the
system Python.

The failure modes that cost the most time:

- **RTX 5080 is `sm_120` (Blackwell).** A plain `pip install torch` yields a **CPU-only** build here.
  PyTorch must come from the cu128 index — use the command in `ENVIRONMENT.md`.
- **OpenCV 5.x removed `cv2.CascadeClassifier`.** The venv has OpenCV 5.0.0, so use
  `FaceDetectorYN` (YuNet) — which is what the project uses anyway. Do not reintroduce Haar.
- **`MUSIQ` and other transformer IQA models blow up VRAM on full 8K images** (tried to allocate
  39 GB). Always cap the long side (≤1024 px for IQA) before inference.
- Cap GPU memory with `torch.cuda.set_per_process_memory_fraction(0.80, 0)` so a mistake degrades
  into an exception instead of spilling into system RAM.

## Data locations

| What | Where |
|---|---|
| Test corpus | `D:\Pictures\DSLRs\2025` (498 GB, 5,530 `.ARW`, 1,386 `.DNG`) |
| Lightroom catalog | `C:\Users\phnjs\Pictures\Lightroom\Lightroom Catalog-v13-3.lrcat` (726 MB) |
| NAS shares | `L:` `M:` `P:` `S:` → `\\192.168.2.33` |
| ffmpeg | `T:\ffmpeg\ffmpeg.exe` |

Read the Lightroom catalog **read-only** — it may be open in Lightroom:

```python
sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
```

Never key photos by filename alone: ARW and its LR-converted DNG can share a basename
(653 such pairs in 2025, 491 in `2025-05-17`), and the camera counter repeats across years. Key by
(folder, basename). When both exist, the DNG is the photo's identity in the catalog, but pixels
come from the ARW (larger preview) — and an XMP sidecar must never be written beside a DNG.
