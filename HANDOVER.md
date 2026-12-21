# DSLR RAW Screening Assistant — Handover Document

> **Production engine note (2026-12): the production service stack (`rawselect` in `backend/`, Darkroom Web SPA in `web/`, Lightroom Classic bridge in `lrplugin/`, and TrueNAS containers in `deploy/truenas/`) is documented in [`docs/architecture.md`](docs/architecture.md) and [`docs/hdr-export-plan.md`](docs/hdr-export-plan.md).** The empirical measurements and findings below remain the foundational benchmark record; `tools/` is kept frozen as the local research reference.
>
> **Status (2026-10-14): pipeline built in `tools/`; the working tool is `cull.py` + `category.py` + `viewer.py` (rapid screening, per-category rules). The learned taste ranker is shelved — see §7 and §8.**
> This document records everything measured so far so work can continue without re-running experiments.
>
> Author of experiments: Claude (pi harness). Handover target: Opus (or any successor model).
> Last updated: 2026-10-14 (sections 7 and 8; §1–6 are the original 24-image findings, kept as written and corrected in §8.1).

---

## 0. TL;DR — the three findings that shape the whole design

*(Numbers below are the n=426 / 31-shoot results of §8.1; the original n=24 figures were
superseded where they differ.)*

1. **The wide pass never needs to decode RAW files.** Sony A7R3 `.ARW` carries an embedded
   `1616×1080` JPEG preview (~0.39 MB); a 1.5 MB header read gets it (LR DNGs: 1024×683 preview,
   2.5 MB header). I/O per photo drops from ~82 MB to ~1.5 MB (**~54×**).
2. **For *ranking and grouping*, the preview is good but not lossless.** IQA Spearman
   ρ(preview, full) = **0.75–0.92** depending on the metric (nima best at 0.922); half-size
   decode is ~lossless (0.996–1.000). DINOv2 grouping is **equal** on preview and full
   (shoot AUC ~0.88; burst AUC **0.978**).
3. **The preview is blind to slight misfocus and shifts absolute scores.** Native Laplacian
   on the preview does not react until ~2 full-res px of blur (half reacts at 1 px). Absolute
   offsets are mostly a Lightroom-DNG effect: BRISQUE preview/full **1.05× on ARW, 1.84× on DNG**.
   Rank *within a burst*; never threshold on preview scores.

**Bottom line:** preview-based pipeline is viable for a two-stage funnel (preview for the wide pass,
half-size decode only for finalists). It is *not* viable for detecting slight misfocus.

---

## 1. Machine & environment (measured, not assumed)

| Item | Value |
|---|---|
| CPU | AMD Ryzen 9 7950X3D, 16C / 32T |
| RAM | 48 GB DDR5-5600 (2×24 GB) |
| GPU | **NVIDIA RTX 5080, 16 GB** (Blackwell, **compute capability sm_120**) |
| OS | Windows 11 Pro |
| Python | 3.12.10 (`C:\Users\phnjs\AppData\Local\Programs\Python\Python312`) |
| `uv` | present (used for installs) |
| ffmpeg | `T:\ffmpeg\ffmpeg.exe` |
| CUDA toolkit | v13.4 (`nvcc` present) |
| Local D: | 7.2 TB total, 4.4 TB free, **1.5 GB/s read** |

### Critical environment gotchas (each actually cost time)

- **PyTorch must be cu128+ for sm_120.** Default `pip install torch` gives a CPU-only build on this
  machine. Working command:
  ```
  uv pip install --system --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```
  Verified working: `torch 2.11.0+cu128`, `arch list` includes `sm_120`, matmul on GPU OK.
  Older cu121/cu124 wheels fail with `no kernel image is available for execution on the device`.
- **`opencv-python-headless` 5.x removed `cv2.CascadeClassifier`.** Only the experiments used
  Haar; the venv runs 5.0.0 and `tools/` use `FaceDetectorYN` (YuNet). Pin `<5` only to re-run
  `experiments/`.
- **MUSIQ / transformer IQA on full 8K images blows up VRAM**: attention tried to allocate
  **39 GB** on a 16 GB card and spilled into system RAM. Always cap the long side before running IQA.
- Windows bash `/tmp` maps to `C:\Users\phnjs\AppData\Local\Temp` — keep paths explicit.

---

## 2. Data inventory (measured on this machine)

### 2.1 `D:\Pictures\DSLRs\2025` (primary test corpus)

- **498 GB** total, 31 shoot folders (`2025-04-22` … `2025-12-31`).
- **5,530 `.ARW`** @ **81.7 MB** average (A7R3 42 MP uncompressed).
- **1,386 `.DNG`** @ **38.8 MB** average. Breakdown:
  - **1,371 are `_NJS…`** → these are the user's **Lightroom lossless-compressed DNGs**.
  - 15 are `DJI_…` → drone DNG (different sensor, 720×1280 portrait preview, `_D` suffix).
- Also 44 `.xmp` sidecars, 15 `.JPG` (DJI companions), 3 `.mp4`.
- **Evidence of duplicates:** in `2025-05-17`, 1022 ARW + 616 DNG, of which **491 share the same
  basename**. Keying by basename is mandatory or photos get analyzed twice.

Per-folder file counts ranged from 6 to **1,669** (`2025-05-17`).

### 2.2 Lightroom catalog

`C:\Users\phnjs\Pictures\Lightroom\Lightroom Catalog-v13-3.lrcat` — **726 MB**, 127 tables,
**50,173 images** in `Adobe_images`.

Root folders recorded: `D:/Pictures/DSLRs/`, `P:/DSLR/`, `D:/GoogleDrive/Lightroom_Output/`.

Year distribution: 2024→19,666 · 2023→14,444 · 2016→8,045 · 2025→6,419 · 2026→1,041 · rest small.

⚠️ **The catalog has essentially NO labels to learn from:**
`rating = None` for **50,139** of 50,173; only 7×3★, 1×4★, 26×5★. `pick=1` for exactly 1 image.
**⇒ There is no ground-truth dataset. Supervision must be bootstrapped** (active learning or manual
seed labelling). This invalidates the earlier "train an LTR on your own ratings" plan as written.

Read it **read-only** while LR may be open:
```python
sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
```

Useful join (verified):
`Adobe_images.rootFile → AgLibraryFile.id_local`, `AgLibraryFile.folder → AgLibraryFolder.id_local`,
`AgLibraryFolder.rootFolder → AgLibraryRootFolder.id_local` (column is `absolutePath`).

### 2.3 NAS (was the bottleneck; user reports it is now fixed)

- Shares: `L: Download`, `M: Movies`, `P: Pictures`, `S: highspeed` — all on `\\192.168.2.33`.
- Client: Intel I225-V 2.5 GbE, IP `192.168.2.38`; ping to NAS < 1 ms.
- **Measured throughput was only ~12 MB/s**, and **4 parallel streams did NOT aggregate**
  (3.2 + 3.0 + 3.0 + 2.9 ≈ 12 MB/s total) → server-side or SMB-side cap, not link saturation.
- **User later reported this has been fixed.** ⚠️ **NOT re-measured in this session — verify first.**
- Even at 12 MB/s the preview trick made full-corpus ingest feasible: 5,530 × 2 MB ≈ **11 GB** vs
  498 GB for full pulls.

Relevant NAS paths seen: `P:/DSLR/` (by year), `P:/DSLR_output/`, `P:/DSLR_portrait_RAW/`
(BW2024, CP30), `P:/DCIM/`, `P:/uncataloged/`, `P:/Immich/`.

---

## 3. The preview-extraction technique (core of the pipeline)

### 3.1 Measured preview facts

| Container | Embedded preview | Offset | Notes |
|---|---|---|---|
| A7R3 `.ARW` (82 MB) | **1616×1080, ~305–430 KB** | **0.14 MB** | plus a 120×160 thumbnail at 0.04 MB |
| LR lossless `.DNG` (35 MB) | **1024×683**, ~60 KB | 0.35 MB | **low-res** — see §5 |
| DJI `.DNG` (11.5 MB) | 720×1280 | 0.09 MB | portrait, different pipeline |

`rawpy.extract_thumb()` returns **the same 1616×1080 JPEG** as a raw byte-scan — the two agree.

### 3.2 Header-only extractor  (**SUPERSEDED — do not reuse this code**)

> The code below is kept as a record. Over the full 2025 tree it returned an unusable segment for
> **693 of 5,530 ARW (12.5%)** (non-decodable fragments, or the preview beyond 1 MB), it has no
> orientation handling, and on Lightroom DNGs it can return a 512×448 *tile*. Use
> `tools/rawscreener.extract_preview()` instead (largest decodable JPEG, 2.5 MB head for DNG, tile
> sets skipped, escalating reads). See §8.1.

```python
import struct

def jpeg_dims(b: bytes):
    """Return (w, h) from the first SOF marker in a JPEG byte string."""
    i = 2
    while i < len(b) - 9:
        if b[i] != 0xFF:
            return None
        m = b[i + 1]
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m == 0xD9:
            return None
        l = struct.unpack(">H", b[i + 2:i + 4])[0]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            return struct.unpack(">HH", b[i + 5:i + 9])
        i += 2 + l
    return None


def extract_preview(path, head_bytes=2_500_000, min_w=320):
    """Read only the file header; return the largest usable embedded JPEG."""
    with open(path, "rb") as fh:
        b = fh.read(head_bytes)
    best = None
    i = b.find(b"\xff\xd8\xff")
    while i != -1:
        j = b.find(b"\xff\xd9", i)
        if j != -1:
            seg = b[i:j + 2]
            d = jpeg_dims(seg)
            if d and d[0] >= min_w and (best is None or len(seg) > len(best)):
                best = seg
        i = b.find(b"\xff\xd8\xff", i + 3)
    return best
```

Validated live over SMB: 10/10 files, ~150–330 ms each, previews decoded cleanly with ffmpeg.
**`head_bytes=1_000_000` suffices for ARW; `2_500_000` for DNG.** *(Superseded, §8.1: 34 of
5,530 ARW have the preview beyond 1 MB and 659 returned non-decodable fragments; `tools/rawscreener.py`
reads 2.5 MB, keeps the largest decodable JPEG and skips the DNG tile sets.)*

### 3.3 Extraction-cost table (single file, RTX 5080 box)

| Method | Time | Resolution | Notes |
|---|---|---|---|
| Embedded preview (header read) | **8 ms** | 1616×1080 | what the pipeline should use |
| `rawpy` `half_size=True` | **194 ms** | 3984×2660 | good fallback for finalists |
| `rawpy` full postprocess | **806 ms** | 7968×5320 | never needed for screening |

---

## 4. Experiment log — what was run and what came out

All scripts live in `experiments/`, raw outputs in `results/`.
Paired dataset: **24 ARW** across 6 shoots (portrait + general), each rendered 4 ways:
`prev` (embedded), `half`, `full`, `fullatprev` (full raw decode downscaled to preview size —
this variant **isolates process differences from resolution differences**).

### EXP 1 — IQA ranking fidelity  (`iqa_cmp2.py` → `results/iqa_cap1024.json`)

All inputs capped to long side **1024 px** (IQA models are trained at ~1K; also required to fit VRAM).
Spearman ρ vs the `full` decode:

| metric | prev | fullatprev | half | full |
|---|---|---|---|---|
| musiq | 0.823 | 0.930 | 0.994 | 1.000 |
| topiq_nr | **0.923** | 0.972 | 0.999 | 1.000 |
| nima | 0.816 | 0.975 | 0.997 | 1.000 |
| clipiqa | 0.877 | 0.893 | 0.981 | 1.000 |

Mean-score bias (variant mean ÷ full mean) was **small: 0.94–1.02** for learned metrics.
Running time after cap: **17–24 ms/img** (`prev`/`half`/`fullatprev`), `musiq` on `prev` pays a
one-off 316 ms due to first-call resize.

**Reading:** `half` is essentially lossless for ranking (ρ≥0.98). Real camera `prev` ranks solidly
but not perfectly (ρ 0.82–0.92) — and notably it is *not* explained by resolution alone
(compare against `fullatprev`, which shares the preview's resolution but is a clean raw decode).

### EXP 2a — top-k selection overlap  (`exp2.py`)

| metric | top-10% | top-15% | top-25% | top-50% |
|---|---|---|---|---|
| musiq (preview) | 100% | 67% | 83% | 75% |
| **topiq_nr (preview)** | **0%** | 33% | 83% | 100% |
| musiq (half) | 50% | 67% | 100% | 100% |
| topiq_nr (half) | 100% | 100% | 100% | 100% |

⚠️ Thin-sample warning: top-10% here is **2 of 24 images**. The `topiq_nr` 0% is one flipped pair,
not a robust result. **Re-run on ≥300 images before trusting any of this.** Watch for the known
failure mode: `topiq_nr` (NR-IQA) responds to resolution/sharpness, so it may be picking the
sharpest *file*, not the best photo.

### EXP 2b — blur / defocus sensitivity  (THIS IS THE HARD LIMIT)

Score drop relative to each path's own sharp baseline (1.000 = did not notice):

| metric | path | σ=0.0 | σ=0.5 | σ=1.0 | σ=1.5 | σ=2.0 | σ=3.0 |
|---|---|---|---|---|---|---|---|
| musiq | prev | 1.000 | 1.000 | 1.000 | 0.993 | 0.965 | 0.854 |
| musiq | half | 1.000 | 1.000 | **0.948** | 0.806 | 0.666 | 0.492 |
| topiq_nr | prev | 1.000 | 1.000 | 1.000 | 0.979 | 0.893 | 0.676 |
| topiq_nr | half | 1.000 | 1.000 | **0.824** | 0.611 | 0.507 | 0.395 |

**Conclusion: slight misfocus (σ ≤ 1 px at full-res) is invisible in the preview.**
Classical Laplacian agrees: at σ 0.0→0.5→1.0 the preview's Laplacian differential was
**+0.00σ, +0.00σ, +0.02σ**, while full decode was **+0.63σ, +1.28σ, +0.88σ**; overall
Spearman ρ(prev, full) for the blur ladder was only **0.492**.

**⇒ If near-miss focus detection matters, the finalists MUST be re-read at `half_size` or full.**

### EXP 2c — within-burst ranking (the real culling task)

Consecutive frames, 6 per burst, top-1 pick agreement between preview and full ranking:

| metric | mean ρ | bursts where pick matched |
|---|---|---|
| musiq (NIMA-like NR) | 0.586 | 2 / 4 |
| **topiq_nr** | **0.929** | 3 / 4 |

`topiq_nr` led here, but the sample is 4 bursts: at n=426 (§8.1) it ranked 4th of 5 on
ρ(preview, full) (0.818; nima 0.922), and on 24 real bursts the preview's top-1 matched the full
decode in only 12–15/24 for any metric. Do not read a winner off this table.

### EXP 3 — embeddings & clustering  (`exp3_embed.py`; **n=24 — superseded by §8.1**: the preview advantage did not replicate)

DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`), capped 518 px, cosine similarity.
Ground truth = "same shoot folder = same scene".

| variant | AUC | same-scene sim | diff-scene sim | margin |
|---|---|---|---|---|
| **DINOv2-S / prev** | **0.961** | +0.602 | +0.097 | +0.505 |
| DINOv2-S / half | 0.933 | +0.592 | +0.109 | +0.482 |
| DINOv2-S / full | 0.933 | +0.588 | +0.105 | +0.483 |
| pHash / any | **0.585–0.593** | — | — | — |

**The preview is the *best* variant here** — the clean raw decode is *less* discriminative for
scene identity. **pHash is useless for this task** (AUC ≈ 0.59, barely above chance) — do not use
perceptual hashes for scene grouping.

Agglomerative clustering (cosine, average linkage):

| variant | thr | clusters (truth 6) | ARI | NMI |
|---|---|---|---|---|
| prev | 0.45 | 11 | 0.755 | 0.891 |
| prev | 0.65 | 6 | 0.738 | 0.872 |
| half | 0.55 | 11 | 0.755 | 0.891 |
| half | 0.65 | 8 | **0.799** | **0.901** |

Preview and half are comparable for clustering. True bursts need EXIF `captureTime` as a second
channel — the catalog already has it, and EXP 3 clusters at the *folder* level, not yet at burst level.

### EXP 4a — aesthetics  (`exp4_aes.py`)

| metric | ρ(prev, full) | ρ(half, full) | top-25% overlap prev | half | bias prev/full |
|---|---|---|---|---|---|
| nima | +0.816 | +0.997 | 83% | 100% | 1.007 |
| topiq_iaa | +0.812 | +0.999 | 67% | 100% | 1.021 |
| clipiqa+ | +0.866 | +0.984 | 67% | 100% | 1.091 |
| laion_aes | +0.837 | +0.991 | 83% | 83% | 1.007 |

**Aesthetics is where the preview gap is most visible: top-25% overlap drops to 67–83%** (vs 100%
for half). Confirms the §4 EXP1 story: the camera's processed JPEG shifts *specific* judgments even
though it barely shifts the overall mean. **Final aesthetic shortlists should use half-size.**

### EXP 4b — de-dup  (**answered at n=426, see §8.1**: perceptual hashes cannot separate a duplicate from the next burst frame; 0 byte-identical files in 6,931)

### EXP 4c — DNG specifics  (**answered, see §8.1**: 718 LR-DNG-only shots in 2025; "DNG = the edited files" is false)

### EXP 5 — face / closed-eye on preview  (**PARTIAL, done outside the scripted suite**)

YuNet (`face_detection_yunet_2023mar.onnx`, 233 KB) on 20 ARW, preview vs full:

- **Large faces (≥250 px in the 42 MP frame, i.e. ~50 px in preview): reliably detected.**
- **Small faces (<150 px in frame): frequently missed** (5 of 20 disagreed on face present/absent).
- Agreed on face present/absent for **16 / 20 = 80%**.
- A first attempt with Haar cascades was **discarded** — it produced 61 spurious "faces" on
  full-res images. Do not use Haar.
- **Answered (EXP 5d, §8.2):** preview and half decode agree on the eye verdict only for faces
  **>= 250 px wide in the full frame**; below that neither pass can judge eyes.

### EXP 6 — VLM arbitration  (run 2026-10-14; verdict: **drop from the culling decision**)

Script `experiments/exp6_vlm.py` (untracked). Qwen2.5-VL-7B-Instruct in bitsandbytes nf4 (the AWQ
checkpoint needs autoawq/gptqmodel, not installed; same ~6 GB class): 5.51 GB resident, 11.35 GB
peak, 12 s load. Florence-2-base: 0.61 GB peak. Loaded in separate phases, never together.
Answers read from next-token logits (digit 0-9 expectation, P(Yes), P("1") vs P("2")).

**Ground truth (small, provisional):** the user's 36 decided pairs from active-learning batch 1
(loop-selected near-ties / disagreements / random) + 25 exported-or-edited frames vs the sibling the
score ensemble would pick. n=61 pairs. Brackets are 95% Wilson intervals.

| method | user pairs (n=36) | exports vs ensemble pick (n=25) | all (n=61) |
|---|---|---|---|
| VLM pairwise, both orders averaged | 61% [45-75] | 44% [27-63] | **54% [42-66]** |
| VLM per-image rating compared | 56% [40-70] | 60% [41-77] | **57% [45-69]** |
| Qwen judging from two Florence captions | 44% [30-60] | 60% [41-77] | 51% [39-63] |
| score-ensemble prior (no VLM) | 47% [32-63] | 32% [17-52] | 41% [30-54] |

- **Position bias dominates pairwise answers:** slot 2 chosen in 84% of 122 asks; the same frame
  was chosen in both orders for only 5% [2-13] of pairs.
- **Per-image ratings do not separate burst siblings:** expected rating 7.58 ± 0.31 on 0-9 over all
  120 images; median |gap| within a user pair 0.034, < 0.1 for 83% of pairs.
- **Preview is enough (Q1, n=40):** rating ρ(preview, full@2x preview) = 0.917 vs 0.952 between two
  renderings of the full decode; sharp-verdict flips 3-5/40 for every pairing, eyes-closed flips
  0-1/20. The answer changes no more from preview→full than between two full renderings.
- **Blind to misfocus (n=20):** Gaussian blur σ = 3 full-res px turned "sharp" into "not sharp" in
  1/20 frames at preview size and 2/20 at 3.5 MP; mean rating moved 7.39 → 7.31. It cannot do S6's job.
- **Throughput:** 1.00 s per image at preview size (2,301 tokens), 2.70 s at 3.5 MP, 2.64 s per
  pair, 74 ms for a text-only caption comparison. Florence-2-base: 0.58 s per caption.
- **Florence captions are a detour:** word overlap preview vs full decode of the *same* frame
  (Jaccard 0.67) is no higher than between the two different frames of a pair (0.62), so caption
  differences inside a burst are noise; judging from captions is at chance (51%).

Conclusion: at n=61 nothing the VLM does is distinguishable from chance on the cases the ensemble
cannot separate, and it cannot see focus. Not used in S7. Re-test only with a different approach
(e.g. a fine-tuned or explicitly position-debiased judge) and more user decisions.

---

## 5. Learnings that contradict the original plan

1. **"Train an LTR on your LR ratings" — dead as written.** 50,139 / 50,173 images are unrated and
   exactly one is picked. There is no supervision. Must bootstrap (active learning, or a manual seed set).
2. **Preview ≠ free for absolute thresholds.** (n=24 figure BRISQUE 48.1 vs 20.8; at n=426 the offset is
   1.05× on ARW and 1.84× on LR-DNG previews — §8.1.) `topiq_nr` +1.3% vs `fullatprev`
   −5.9%. Calibrate on previews, or rank relatively within a shoot.
3. **`fullatprev` beats `prev` on every metric.** The preview's error is **processing** (in-camera
   sharpening, JPEG), not resolution — proven by the fact that a clean raw decode *at the same
   resolution* scores closer to `full`. So you cannot fix the gap by upscaling a preview.
4. ~~The preview is genuinely *better* for embeddings~~ **Did not replicate at n=426** (prev 0.877,
   half 0.880, full 0.879). The preview is *equal* for grouping, and much cheaper — use it for that.
5. **pHash is not a scene-similarity tool** (AUC 0.59). Reserve it for exact/near-exact dupes only.
6. **The LR catalog is more useful as a free index than as a label source.** Its `captureTime` and
   path records avoid slow NAS directory walks entirely.

---

## 6. Recommended architecture (revised by the data)

```
S0  Query lrcat (read-only SQLite)      → worklist + captureTime, zero NAS cost
S1  Header-read 1–2 MB → embedded JPEG  → 82 MB → ~400 KB, 8 ms/file
S2  Local cache (D: has 4.4 TB free)    → never touch NAS twice for the same file
S3  Cheap CV pass (OpenCV, CPU)         → Laplacian var, histogram clipping
S4  DINOv2-S embeddings + captureTime   → burst grouping   [preview = full here, and far cheaper]
S5  IQA + IAA scoring                   → wide pass on preview; rank within burst (nima, laion_aes)
S6  Re-read FINALISTS at half_size      → this is where real focus/aesthetic calls get made
                                            (~0.3 s ARW / ~1.2 s DNG each under load;
                                            194 ms was a single-file ARW timing)
S7  VLM only on near-ties               → DROPPED (EXP 6: at chance on hard pairs, blind to focus)
S8  Write XMP sidecar                   → DORMANT: ARW-only shots, dry run; the viewer's
                                            marks and export lists replaced it (§8.6)
```

**Why the funnel matters:** the preview cannot judge slight misfocus (§8.1: no response below
~2 full-res px of blur — the EXP 2b ladder itself was invalid), and EXP 4a shows
aesthetic top-25% degrades to 67–83%. So: **use the cheap preview for everything wide, then spend
real decode time on the shortlist.** That inverts the naive "decode everything small" approach and
is the central design conclusion of this investigation.

---

## 7. Where things stand / next steps  (updated 2026-10-14)

Done since the first handover: NAS re-measured (§8.1), paired dataset rebuilt at n=426 (§8.1),
EXP 4b/4c/5d answered, EXP 6 (VLM) run and dropped, production pipeline `tools/` built, active
learning loop run with real user decisions (§8.3), weak labels from all catalog years (§8.4),
random test set and the switch to culling (§8.5), every frame rated in a viewer (§8.6), colour
management (§8.7), breakdown and gated personal score (§8.8), three categories (§8.9).

**Direction change (user, 2026-10-14):** the tool is for *rapid initial screening* — reject obvious
flaws inside a burst, then flag near-duplicate groups for manual choice. High precision is not
required. The learned taste ranker is shelved (see §8.5).

Next, in order:
1. **Use `tools/cull.py` on real shoots** (after `tools/category.py`, §8.9) and have the user review its reject sheets; tune with
   `cull.py tune --portrait` as more decisions come in (since 2026-10-15 `tune` scores on the
   same scenes `run` uses; earlier tune numbers were on 2-s bursts). Its known weak spot is motion blur that
   changes a frame's appearance (missed, not wrongly rejected).
2. **Selection happens in `tools/viewer.py`** (model stars + the user's own marks, stored only in the index; nothing written to files or Lightroom). If results ever need to reach Lightroom: XMP only beside ARW targets with no existing sidecar
   (sidecars beside DNGs are read as the DNG's metadata); otherwise a list/collection.
3. Optional: the cross-year test (NAS index `D:\rawscreen_nas` ready: 14,049 photos, 343 strong
   user choices) — only if the ranker is revived.

**Housekeeping:** experiment scripts (`experiments/`) and their JSON (`results/`) are kept on disk
but not versioned. The paired dataset lives in `%TEMP%\imgtests_n300` (34 GB, regenerable with
`experiments/build.py`). Working caches live on `D:`, never in `%TEMP%`: `D:\rawscreen_al`
(2025, 7 shoots, **the user's decisions**, weak_labels*.json) and `D:\rawscreen_nas` (NAS
training set). The old `%TEMP%\rawscreen_al.migrated` copy is a backup only.

---

## 8. Measurements since the first handover (2026-10-14)

### 8.1 Rebuild at n=426 (31 shoots, 340 ARW + 86 DNG, 24 real bursts)

- **NAS:** single stream 90–100 MB/s (was 12); 4 streams 109 MB/s, 8 streams 115 MB/s — parallelism
  adds ~20%. Header reads are latency-bound: 13 files/s serial, 55 at 8 threads, 69 at 16.
- **Extractor (§3.2) defects:** it failed on 693 of 5,530 ARW (12.5%): 659 returned non-decodable
  fragments with garbage SOF sizes, 34 had the preview beyond 1 MB. Fixed in `tools/rawscreener.py`
  (largest *decodable* JPEG; DNGs need a 2.5 MB head and their 512x448 tile sets must be skipped).
  The embedded JPEG carries no orientation; rotate by rawpy `sizes.flip`.
- **IQA rho(preview, full), cluster-bootstrap CI:** nima 0.922, musiq 0.896, clipiqa 0.883,
  topiq_nr 0.818 (4th of 5; it led at n=24), brisque 0.748. half is ~lossless (0.996–1.000).
- **BRISQUE offset is a DNG-preview effect:** ARW prev/full 27.1/25.9 (1.05x, CI includes 1);
  LR-DNG 41.2/22.4 (1.84x). The "48.1 vs 20.8" headline is DNG-driven.
- **Blur (the legacy ladder was invalid** — it applied 2.5x more blur to half than to prev):
  native Laplacian, median ratio at sigma 1.0 full-res px: prev 1.000, half 0.350, full 0.044;
  prev first responds at sigma 2.0. Half is blind to sigma 0.5 (0.997 vs full 0.370).
- **Real bursts (24):** top-1 pick matches full — preview 12–15/24, half 21–22/24.
- **Embeddings:** shoot-level AUC equal for all variants (~0.88); **burst-level AUC 0.978**
  (same-burst cos 0.934 vs 0.355).
- **De-dup:** 0 byte-identical groups in 6,931 files; burst-adjacent frames reach Hamming 0 on every
  perceptual hash, so hashes cannot tell "same shot twice" from "next frame".
- **2025 catalog:** 653 ARW/DNG twins, 718 LR-DNG-only shots; only 0.3% of ARW / 2.2% of DNG carry
  any real develop edit (`hasDevelopAdjustmentsEx` is set on 100% and means nothing).

### 8.2 Faces and eyes (EXP 5d)

YuNet has 5 landmarks only — no EAR from it. mediapipe FaceLandmarker on a **fixed-size** face crop
(whole images and variable crops both fail). Plausibility test: below 250 px face width the
full-res model calls 38–73% of faces "closed" (montages show open eyes) → model failure, not blinks.
At **>= 250 px** preview and half agree (recall 90%, false alarm 4–5%). Provisional: no confirmed real
blink in the sample. Eye-patch sharpness (patches at the two YuNet eye points) separates a
user-flagged soft burst cleanly where the whole-face crop failed (a sharp prop in front of the face).

### 8.3 Active learning with the user (`tools/activelearn.py`)

- **The component scores do not encode the user's taste:** the fused score agrees with the user's
  decided pairs 47–49%; it puts the user's exported frame first in 32% of bursts (chance 20%, n=25).
- **User consistency:** batch 1 was repeated (same 40 pairs): same choice on **18/24 (75%)** pairs
  decided both times — the practical ceiling for any model on hard pairs. Implies ~30% effectively
  random answers; the simulated label budget at that noise is **~500 decided pairs**.
- **Position bias:** right-hand frame chosen 42/61 regardless of content → sides now randomised.
- **"Too similar" (down arrow) means interchangeable**, not unsure; trained as soft ties. It tracks
  DINOv2 cosine: 2% below 0.95, 79% at >= 0.98 → pairs at cosine >= 0.98 are no longer asked.
- **At 106 decided pairs** (+51 ties), leave-one-out: ~62–66% with all features, ~70% with the
  content features only — intervals overlap; not conclusive.
- **Content signal (n=61–106 pairs):** the user prefers the frame with more camera-directed gaze
  (66%, p≈0.02). The apparent preference for the *less* sharp eye patch (63% of 92 pairs) was
  mostly artefact — blinks (hard lash line), glasses glare, and patches landing on hair when no
  eye is visible. Gated to open, visible, near-frontal eyes it is 41% of 56 pairs (p=0.23), and
  the model now uses it only under that gate. *(Both eye numbers are superseded: until 2026-10-15
  the gate's blink/yaw came from a different face than the eye patch in a third of multi-face
  frames — §8.10.)* Raw "other faces" counts point the wrong way
  because intended group shots dominate.
- **At 142 decided pairs** (+54 ties): nested LOO 59% [51–67] with CV-chosen shrinkage (pair-level
  folds — see §8.10 for the burst-level numbers; 55% at
  the old fixed l2); the unlabelled prior 46%. Accuracy on the loop's own pairs falls over time
  (older half 59%, newer 51%) because the loop asks the hardest pairs — a fixed random test set
  (`label --test 60`) is now the progress measure.
- **Feature freeze:** ~60 stored columns, 43 used by the model; both companion/bystander
  heuristics (face-based and Keypoint R-CNN person-based) are stored but shelved.

### 8.4 Weak labels from the catalog (`tools/weak_labels.py --years all`)

Bulk steps (same step at the same second on >= 20 images — e.g. 2023's Auto on 7,010 frames) are not
choices. Individual edits/exports give **424 strong labels** (2023: 214, 2024: 92, 2025: 47, …),
1,963 choice-vs-sibling pairs in 237 bursts. Since the user moved to an Apple workflow, 2025 picks
show up only as exports in `D:\GoogleDrive\Lightroom_Output` (53 files, Apr–Oct 2025). The Immich
library is **not** used (user decision).

### 8.5 Fixed random test set and the switch to culling (2026-10-14)

- **Test set:** 60 uniformly random within-burst pairs (`label --test`), 41 decided. It has
  since been used to pick the quality score (§8.6), the delete margin and the personal-score gate
  (§8.8), so it is a *selection* set now, not a clean held-out one; a final number needs a fresh
  random batch. The model
  trained on 142 loop-selected decisions: **41–49%**; trained on catalog weak labels only: 59%;
  unlabelled fused prior: 59%; best single scores: topiq_nr 68% (28/41), preview brightness 66%,
  musiq 63% (best-of-43 on 41 pairs — optimistic). The loop's hardest-pair decisions did not
  transfer to ordinary pairs; the ranker is shelved.
- **`tools/cull.py`** (rules in `tools/README.md`), tuned on the user's portrait frames
  (face >= 250 px; `tune --portrait`): the eye-patch focus measure rejected an exported frame at
  every setting and agreed with the user 44–64% *(does not reproduce on the 2026-10-15 index:
  0 exported frames rejected at any eye setting, agreement 39–58% on 12–14 pairs)*; the
  sharpest-tile measure at 0.15 rejected ~1% and no exported frame. Visual review of the rejects showed two failure modes, both fixed: focus
  compared across different compositions in one burst (stage wide shot vs close-ups), and an
  absolute clipping rule firing on bright skies. Final 2025 run: 23 rejects (12 focus, 11 eyes;
  after the 2026-10-15 re-run 33: 24 focus, 9 eyes),
  **0 of 28 exported frames rejected**; 557 choose-groups contain 53 of the user's 71 "too similar"
  pairs. Neither DINOv2 similarity nor person-head sharpness separates "blurred copy of the same
  shot" from "different framing" (cos 0.57–0.73 vs 0.54–0.68), so some motion-blurred frames are
  missed by design.

### 8.6 Rating every frame (2026-10-14)

User requirement: single shots rated on their own quality; burst / near-duplicate frames rated
with the deletable ones auto-marked; review in a viewer, never in Lightroom. `cull.py` now works
on **scenes** (capture gap <= 60 s and visually similar, cos >= 0.85): 550 scenes for 3,651
frames, 137 single shots. Own quality = shoot percentile of topiq_nr + musiq -> 2-5 stars.
Auto-delete inside groups only with a margin: marking every non-best member hit **12 of 28**
exported frames at chance agreement; requiring a score gap >= 0.20 marks 9% of frames, **1 of 28**
exported, and the user kept the other frame in 6/7 loop and 4/5 random test pairs (tuned on the
same data — optimistic). Focus rules for standalone rejects stay weak: neither the median tile,
DINOv2 similarity nor person-head sharpness separates real blur from different framing.
`tools/viewer.py` shows all of it; the user's marks are stored only in the index.

### 8.7 Colour management (2026-10-14)

The embedded preview JPEGs carry no ICC profile or EXIF colour-space tag; the RAW's TIFF header
does. Measured: the 2025 A7R3 ARWs are **Adobe RGB** (9 of 10 shoots; 3,071 of 3,651 frames in
`D:\rawscreen_al`), Lightroom DNG previews are sRGB (NAS: 13,900 sRGB, 149 Adobe RGB). Until now
they were shown and scored as sRGB (desaturated; ARW and DNG in one shoot scored on different
colour footings). Fix: Adobe RGB previews are cached as converted sRGB copies for all scoring;
the viewer sends the original Adobe RGB pixels tagged with an Adobe RGB ICC profile (built in
`tools/iccprofiles.py`; Windows' `AdobeRGB` entry is a 0-byte placeholder). The conversion matches
LittleCMS exactly on test patches and to 0.03 levels on real previews. A rawpy sRGB decode is not
a valid colour reference for camera previews (no Creative Style: chroma 8.5 vs 10.9–13.0).

### 8.8 More ratings? (2026-10-14)

Candidate sub-ratings vs the user's choices (random test pairs n=22–41 / loop pairs n=92–142):
current score (topiq_nr + musiq percentile) 68% / 56%; topiq_nr or musiq alone 63% / 51%; face
sharpness 60% / 43%; NIMA 50% / 56%; LAION 48% / 56%; exposure 39–54%; eyes open 50%; gaze 45% /
59%; head frontal and face size ~50%. None beats the current score, so they are shown in the
viewer as an explanatory breakdown only. A personal score (`tools/personal.py`) trains on the
user's viewer marks (ordinary frames, unlike the loop's hardest pairs) and is published only if
it beats the current score on the random test set. Ranking single shots against each other is not
needed (user).

### 8.9 Three categories, different culling (2026-10-14)

User: portraits are culled fully; for documentary/street and landscape only the bad (out-of-focus)
frames need marking. `tools/category.py` labels each frame by CLIP ViT-B/16 zero-shot (best of
4–6 prompts per category; still life counts as documentary), then takes the scene majority.
On 60 2025 frames labelled by the agent from contact sheets (P 30 / L 19 / D 11 — **in-sample,
n=60**: the prompts were refined on these same frames, and the user has not checked the labels):
CLIP 56/60 per frame, 57/60 after the scene vote; a person-box heuristic (dominant person =
portrait) 51/60 — crowds behind a subject and stage talks broke it. Expect lower accuracy on
frames the prompts were not tuned on; the viewer's category filter and `K` are the check.
2025 result (re-run 2026-10-15 on the fixed previews; the 57/60 held): portrait 1,787,
documentary 663 (mostly 2025-07-12's stage sessions — checked, not a smoothing artefact),
landscape 1,201.

`cull.py` now keeps, for documentary and landscape frames, only focus rejects and focus checks
(`only_focus`). 2025, re-run 2026-10-15: reject 33 (portrait 16 / documentary 10 / landscape 7),
check 4, 261 groups (portrait only); suggested deletes 196 (5%, was 340 before the routing);
0 of the user's 28 exported frames suggested — a constraint the thresholds were tuned to satisfy,
not an independent result; 25 of the user's 71 "too similar" pairs land in one group. Group-photo focus flags were checked at 1:1 — the flagged frames really are
softer than their best sibling. Wrong categories are fixed per scene with `K` in the viewer
(`category.manual=1`, survives re-smoothing).

### 8.10 Twelve review defects fixed; cache re-run (2026-10-15)

An external review of the code found twelve defects; all are fixed (one commit each) and the
2025 cache was recomputed. What the fixes changed in the measurements:

- **455 twins were scored on the DNG preview.** For ARW/DNG twins where only the DNG is in the
  catalog (455, all in 2025-05-17), S0 never looked for the ARW on disk, so they had the 1024×683
  Lightroom preview (4 of them a 512×448 tile) instead of the 1616×1080 one. S0 now finds the ARW;
  `preview` carries a version and source marker and redoes stale rows, clearing everything
  computed from the old pixels (bursts, finalists, features, persons, category except manual,
  cull). After the re-run: 3,526 ARW / 125 DNG-only previews. The §8.5–8.9 numbers before this
  date were measured with those 455 frames on the small preview.
- **The eye gate mixed two faces.** The eye patches (half stage) came from the largest YuNet face,
  the gate's blink/yaw (content stage) from the focus-chosen face: on 120 random multi-face frames
  the two differed in 39, the landmark columns changed in 20 and the gate flipped in 12 (1,606 of
  3,651 frames have more than one face). Both stages now use the largest face (`people_v` 3; the
  focus-based choice would make an eye-sharpness measure circular). All §8.3 eye-gate numbers
  predate this.
- **CV folds were pair-level and scored ties.** With burst-level folds and ties kept out of the
  test folds, the chosen L2 moved from 100 to 2 (59% burst-CV) and the fixed-test accuracy with
  weak labels from 20/41 to 23/41 (without: 19/41 → 16/41). Pair-level folds had hidden the
  linear-vs-LightGBM gap because ties counted as a sure 50% for both. Shelved verdict unchanged.
- **`tune` grouped by 2-s bursts, `run` by scenes.** On scenes it recommends the same (eye 0.25 /
  blink 0.6 on 12–14 pairs; no tile setting reaches the 10-pair minimum), so the defaults stay.
- **Exposure reject compared across a whole scene.** Now against same-shot siblings (cos ≥ 0.90).
  Either way it fired 0 times on 3,651 frames: the half-decode brightness comes from rawpy with
  auto-brightness, which cancels most exposure differences. The rule is kept but is nearly blind.
- **Finalists were 33% of frames at `--frac 0.15`.** `--frac` is now a budget over in-burst frames
  with each burst keeping its best; on this library the one-per-burst floor gives 973 (26.7%).
- **Uncategorised frames got the portrait cull**; they now get the conservative one and `run`
  warns. **Accepted deletes survived a re-cull**; they are dropped when the model no longer
  suggests them, and starring an `A`-accepted frame releases it. **Ctrl+A** no longer accepts;
  **mark writes** are one UPSERT; the **personal trainer** no longer crashes without test pairs
  or emits NaN JSON; **iqa/person failures** are recorded instead of retried every run; the
  **content stage** rewrites its full column set.
- **Delete export** names both files of a twin; **S8** never writes beside a DNG.

Before → after the re-run (same rules): scenes 549 → 542, groups 258 → 261, rejects 31 → 33
(focus 23 → 24, eyes 8 → 9), suggested deletes 168 → 196 (5%), exported frames suggested 0 → 0,
"too similar" pairs grouped 24/71 → 25/71, category labels 57/60 → 57/60. The person-box
category heuristic cannot be re-scored (the `persons` rows of the 455 twins were cleared and the
shelved stage was not re-run).

### 8.11 Focus / exposure QC on a new portrait shoot (2026-10-19)

Shoot `2026-10-18` (1,317 ARW, a couple/wedding portrait session; in `D:
awscreen_al`). Ran the
whole pipeline. CLIP called 866 frames documentary — posed couple portraits match its "group /
event" prompts and there is no couple prompt — so the shoot was set to portrait by hand
(`category.manual`), as the user shot it. Portrait cull: 12 rejects, 210 groups, 178 suggested
deletes (14%).

The user asked for frames with bad focus or exposure. The existing rules were too weak for that:
the sharpest-tile focus rule misses a soft face over a sharp dress or background, and the exposure
rule reads the auto-brightened half decode (§8.10). `tools/qc.py` was calibrated by eye at 1:1 on
this shoot (**provisional, one shoot**):

- **Face sharpness vs siblings** only works against the *same face*. Matching by position and size
  alone compared bride with groom in close couple shots and sky with "faces"; adding a confident
  detection and a look-alike thumbnail (corr ≥ 0.6) fixed both. At ≤ 0.30× nearly all flagged faces
  were visibly softer; 0.30–0.45× about half.
- **Absolute face softness** (residual of face Laplacian on log face size, robust z) catches bursts
  that are soft throughout, but also intentional foreground blur and false face boxes: only a look.
- **Exposure:** frame brightness vs siblings alone was mostly reframing (more sky, a dark sofa),
  face brightness alone mostly the face turning out of the light; requiring both (≥ 0.7 stop, same
  sign) left 5 frames, all visibly off. Face-box clipping fired on the window behind the head in a
  high-key set until restricted to the inner 60% of the box.

Result: 144 of 1,317 flagged (11%): focus 44, exposure 5, focus? 87, exposure? 8. The user has
not reviewed them yet; the flags are not deletes.

The user was the **second camera** on this shoot, so subjects rarely look into the lens. All 7
"eyes" rejects were checked at 1:1: downcast or averted eyes and posed lowered lids (blink
0.61–0.67), not accidental blinks. `cull.py opt --ignore-eyes on` now switches the eye rules off per
shoot; for 2026-10-18: rejects 12 → 5 (focus only), suggested deletes 178 → 173. The QC flags do
not use eyes or gaze and are unchanged (144).

### 8.12 Speed: shared RAW decode, parallel S6, nvJPEG (2026-10-31)

Profiled on the 2026-10-18 shoot (1,317 frames; the whole pipeline took ~12 min). 54% of the time
was rawpy half decodes (S6 111 s, `features half` 142 s, `content` 123 s) — the same RAW decoded up
to three times; 28% model-bound IQA (S5 68 s, `features iqa` 125 s); embeddings and categories
~55 s, where the CPU JPEG decode (4.1 ms) plus resize (7–11 ms) dwarfed the model (1.8 ms).

- **S6** decodes finalists in a process pool while the GPU scores: 345 finalists 140 s -> 34 s,
  all values identical.
- **`features.py --stage all`** now runs half + content off one decode (decode = 241 ms of a
  439 ms half / 356 ms content worker): 246 s -> 176 s, all 59 stored columns identical.
- **nvJPEG** (torchvision, bundled): 4.6 -> 0.66 ms per preview. Used where decode dominates:
  S4 embed 84 s -> 36 s for 4,968 previews (resize = cv2's Lanczos4 reproduced as two GPU matmuls,
  within 1 grey level; an antialiased GPU resize moved 9% of frames between groups and was
  rejected), category 86 s -> 19 s (CLIP's torchvision-based processor runs on GPU tensors).
  Not used for S5 / `features iqa`: model-bound, decode < 10%.
- **The nvJPEG caveat.** Its pixels differ from libjpeg-turbo by 0.19 levels on average (max 41 at
  chroma edges). The CPU path is bit-reproducible (re-run: 0 changes); the GPU path gives
  embeddings at cosine >= 0.998 to the CPU ones. Migrating `D:
awscreen_al` (4,968 frames,
  `embed --redo`, backup `index.before-nvjpeg-2026-10-31.sqlite`): scenes 739 -> 741, near-duplicate
  groups 471 -> 463 (2% of frames in a changed group), 20 verdicts (0.4%) choose <-> keep, 4
  deletable flags, 1 category, 1 QC flag (exposure? -> exposure). User marks and decisions
  untouched. `meta('embed_path')` now records the path; mixing paths in one index is warned.

**End to end, measured** (2026-10-18, 1,317 ARW, empty cache, same machine, run one after the
other): code before these changes (`b7efdf7`) 559 s (`rawscreener run` 267, `features` 247, cull +
category + cull + qc 45) -> now 353 s (151, 180, 21): **37% faster, 3.4 min saved**. Same cull
results; one QC flag differs (exposure? -> exposure). What remains is model-bound IQA and the
half-size RAW decode itself.

