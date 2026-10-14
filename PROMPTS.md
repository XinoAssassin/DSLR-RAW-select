# Startup prompts for a new session

Copy-paste these in order. Each one is self-contained and states what "done" looks like.
Read `HANDOVER.md` and `ENVIRONMENT.md` first — they are the source of truth.

---

## Prompt 1 — Orient (always run this first)

```
Read HANDOVER.md, ENVIRONMENT.md, and AGENTS.md in full before doing anything else.

Then give me a short brief covering:
  1. The three findings that shape the architecture.
  2. Which measured numbers are trustworthy and which rest on a sample too small to trust.
  3. The list of unfinished experiments.
  4. What you believe the very next action should be, and why.

Do not start writing code yet. Do not re-run any experiment. Do not re-derive conclusions
that HANDOVER.md already records. When you cite a number, say which experiment produced it
and what n it was measured on.
```

---

## Prompt 2 — Verify the environment and the NAS

```
Verify the environment before trusting anything downstream.

Step 1: Confirm the GPU path actually works.
  python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
  Expect 2.11.0+cu128, True, and an arch list containing sm_120.
  If cuda.is_available() is False or sm_120 is missing, do NOT proceed — fix the torch install
  first using the command in ENVIRONMENT.md.

Step 2: Re-measure the NAS. The user reported the throughput problem is fixed, but this was
  never re-verified, and the whole pipeline depends on it. Shares are at \\192.168.2.33
  (L:, M:, P:, S:). Measure sustained single-stream read throughput, then parallel (4 streams)
  throughput, and report whether parallelism now helps.
  Previously: ~12 MB/s single-stream, and 4 streams did NOT scale (still ~12 MB/s total).

Step 3: Sanity-check that the experiment scripts still run.
  cd experiments
  python build.py            # rebuilds the paired dataset from D:\Pictures\DSLRs\2025
  Set DSLR_DATASET to relocate the output; default is %TEMP%\imgtests.

Report the raw numbers. Do not round them into a story, and do not claim anything is fixed
until you have measured it yourself.
```

---

## Prompt 3 — Scale the dataset (highest priority)

```
Every conclusion in HANDOVER.md rests on 24 images from 6 shoots. That is too small to build on.

Rebuild the paired dataset at n >= 300 images across >= 20 shoots.

- Extend experiments/build.py to sample evenly across the whole D:\Pictures\DSLRs\2025 tree,
  not 4 files from 6 hand-picked folders.
- Include both .ARW and the Lightroom-converted .dng files. The DNG path is under-tested and
  its embedded preview is only 1024x683 vs the ARW's 1616x1080, so it may behave differently.
- Keep the four variants per image: prev, half, full, fullatprev. The fullatprev variant is the
  control that separates "processing differences" from "resolution differences" — do not drop it.
- Watch VRAM and RAM. Cap the long side before any IQA inference (MUSIQ on a full 8K image tried
  to allocate 39 GB and spilled to system RAM). Keep the 0.80 memory-fraction guard.
- Budget: this is ~300 full RAW decodes, roughly 15-30 minutes plus I/O. Run it in the background
  if needed and report timing.

Then re-run experiments/iqa_cmp2.py, exp2.py, exp3_embed.py, and exp4_aes.py against the larger set.

Report which conclusions survive and which flip. Explicitly flag any number that changes
sign or magnitude — a flipped result on a real sample is more interesting than a confirmed one.
```

---

## Prompt 4 — Finish EXP 4b and 4c

```
experiments/exp4_aes.py had two bugs that stopped it partway. They are now fixed, but the
experiments have never successfully run. Run them and report.

EXP 4b — near-duplicate detection.
  Previously the script crashed on imagehash.ahash, which does not exist in this build; it now
  uses phash / dhash / average_hash. Note EXP 3 already showed pHash is near-useless for scene
  grouping (AUC ~0.59). The open question is different: is a perceptual hash good enough for
  EXACT / near-exact duplicate detection — i.e. the same shot saved twice, or a RAW and its
  Lightroom re-export? Those are the duplicates that matter for this library.

EXP 4c — DNG specifics.
  Measure how the LR-converted DNG behaves compared to the camera ARW from the same shoot:
  preview resolution, preview fidelity, and how many 2025 files are DNG-only with no ARW twin.
  This matters because the LR DNGs are the files the user actually edited, and they carry the
  weakest embedded preview of any format in the library.

For each, state the sample size and whether the result is conclusive.
```

---

## Prompt 5 — Closed-eye detection on previews (highest-value unknown)

```
This is the most valuable unanswered question in the project: can the embedded preview detect
blinked / closed-eye frames, or must those frames go to the expensive shortlist re-read?

Context from EXP 5 (partial): YuNet detected large faces (>= 250 px in the 42 MP frame, ~50 px
in the 1616x1080 preview) reliably, but missed small faces (< 150 px in frame) — 16/20 agreement
on face-present vs face-absent. A Haar cascade attempt was discarded (61 false faces at full res).
Do NOT use Haar.

Experiment:
  1. Use OpenCV FaceDetectorYN (YuNet, face_detection_yunet_2023mar.onnx) — not Haar.
  2. For each detected face, compute the Eye Aspect Ratio (EAR) from landmarks.
  3. Run it on the preview and on the full decode for the same frames, from portrait bursts
     where eyes are actually visible (e.g. the 2025-05-17 shoot).
  4. Report the smallest face size at which the preview's open/closed verdict still agrees with
     the full-resolution verdict.

Note: opencv-python-headless must stay <5 (5.x removed cv2.CascadeClassifier). YuNet is
available via cv2.FaceDetectorYN; if it is missing, fix the OpenCV version.

Give a concrete operating threshold: "safe to judge eyes when the face is at least N px in the
full frame", and state how you measured N.
```

---

## Prompt 6 — Design the pipeline, then build it

```
Only after the measurements above are settled: design and build the production pipeline.

Write real code under tools/. Follow the architecture in HANDOVER.md section 6, and justify any
deviation from it with a measurement:

  S0  Query the Lightroom catalog read-only (sqlite3, mode=ro&immutable=1) for the worklist
      and captureTime. This avoids slow NAS directory walks entirely.
      NOTE: the catalog has essentially no labels (50,139 of 50,173 images unrated, 1 picked).
      Do not build anything that assumes ratings exist.
  S1  Header-only preview extraction — read ~1-2 MB and parse the embedded JPEG.
      Reuse the validated extract_preview() / jpeg_dims() in HANDOVER.md section 3.2.
  S2  Local cache + SQLite index. D: has ~4.4 TB free. Never read the same NAS file twice.
  S3  Cheap CV pass: Laplacian variance, histogram clipping. Nearly free, kills obvious rejects.
  S4  DINOv2-S embeddings + captureTime for burst grouping. The preview is the BEST variant here
      (AUC 0.961 vs 0.933 on full) — do not "improve" this by decoding more.
  S5  IQA + aesthetics wide pass on previews. Rank WITHIN a burst, not by an absolute threshold:
      preview scores are biased by in-camera sharpening (BRISQUE 48.1 vs 20.8 on full).
  S6  Re-read only the finalists (~10-15%) at rawpy half_size (194 ms each). This is where real
      focus and aesthetic calls get made — the preview cannot see slight misfocus at all.
  S7  VLM only on near-ties. Not yet benchmarked; keep it optional and off by default.
  S8  Write XMP sidecar so Lightroom picks up the result directly.

Key de-duplication rule: key photos by basename, not filename. A RAW and its Lightroom DNG can
share a basename (491 such pairs exist in 2025-05-17). Prefer the DNG when both exist.

Deliver working code with a CLI, plus a short usage note. Do not silently skip S6 — the funnel's
whole point is that the cheap pass cannot judge focus.
```

---

## Prompt 7 — Bootstrap the labels (when you want the score to be personal)

```
The fused "keep or delete" score has no way to learn the user's taste, because the catalog has
no ratings. Build the smallest thing that fixes this: an active-learning loop.

  1. Run the score ensemble over a shoot.
  2. Surface only the pairs it is least certain about (near-ties, and cases where the component
     scores disagree — e.g. sharp but poorly composed).
  3. Have the user adjudicate a small batch (a few hundred decisions, not a few thousand).
  4. Fit a ranking model (LightGBM is enough) to predict the user's choice from the component
     scores. Re-rank, then repeat.

Report how many user decisions are needed before the ranking stops improving meaningfully.

Use the user's own edited files as weak supervision too: the 44 .xmp sidecars record which
frames they actually chose to develop. That is real signal and it is free.
```

---

## Prompt 8 — VLM arbitration (only if you get this far)

```
Benchmark whether a VLM earns its place in the pipeline. It has never been tested here.

Constraint check first: 16 GB VRAM. A Qwen2.5-VL-7B at AWQ (~6-7 GB) fits. Do not load it
alongside the resident models if that pushes past the budget — load models in phases.

Questions to answer with measurements, not opinions:
  1. Feed the 1616x1080 preview instead of the full image. Does the VLM's answer change?
     If the preview is enough, the VLM never needs the expensive decode.
  2. On the hard cases the score ensemble cannot separate, does the VLM actually pick the
     frame the user would pick? Measure agreement, not vibes.
  3. What is the throughput? If it is seconds per image, confirm it only ever runs on the
     shortlist.
  4. Is a cheap Florence-2-base caption a useful intermediate signal, or is it a detour?

Report a clear recommendation: use it, restrict it, or drop it. "It works" is not an answer —
state the throughput, the agreement rate, and the sample size.
```

---

## Standing rules (paste into any prompt if you like)

```
- Read the relevant .md in the repo before proposing anything. HANDOVER.md is the source of truth.
- Every number you report must come with its sample size. Label anything with n < 50 as provisional.
- Never claim a system is fixed or working until you have measured it in this session.
- Prefer measuring over reasoning when the two disagree.
- Keep the repo clean: source + small JSON in the repo, large regenerable renders in %TEMP%.
- Write Python in UTF-8 with explicit encoding="utf-8" and sys.stdout.reconfigure(encoding="utf-8").
- Respect the VRAM guard: cap image long side before IQA, and keep the 0.80 memory fraction.
```
