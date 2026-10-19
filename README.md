# DSLR-RAW-select

Screen DSLR (Sony A7R3) RAW libraries with CV / IQA / embedding / VLM models.

**Read [`HANDOVER.md`](HANDOVER.md) first** — every measurement taken so far, the full experiment
log, the environment gotchas, and the next steps.

## Documents

| File | Contents |
|---|---|
| [`HANDOVER.md`](HANDOVER.md) | Full findings, experiment log, revised architecture, next steps. **Start here.** |
| [`ENVIRONMENT.md`](ENVIRONMENT.md) | Verified hardware, pinned versions, install commands, known traps. |
| [`AGENTS.md`](AGENTS.md) | Conventions for working in this repo (UTF-8, cache hygiene, data locations). |
| [`requirements.txt`](requirements.txt) | Python deps, with the cu128 caveat spelled out. |

## Layout

| Path | Contents |
|---|---|
| `tools/rawscreener.py` | The pipeline, stages S0–S8 (catalog → header previews → cache → CV → embeddings/bursts → IQA → half-size re-read). S8 XMP is dormant: ARW-only shots, dry run by default; the viewer's lists replaced it. |
| `tools/features.py` | Per-frame component scores (IQA, half-size focus incl. eye patches, faces, gaze/pose, people). |
| `tools/cull.py` | **The screening step**: scenes, near-duplicate groups, focus/eyes checks, model stars, suggested deletes. |
| `tools/category.py` | Portrait / documentary / landscape per scene (CLIP zero-shot); routes how `cull.py` treats a frame. |
| `tools/viewer.py` | Browser viewer for review: model stars + your own marks (kept in the index only), 1:1 zoom, colour-managed. |
| `tools/qc.py` | Focus / exposure flags for portrait shoots (same face vs siblings; exposure on the camera preview), shown in the viewer. |
| `tools/personal.py` | Personal score learned from viewer marks; shown only once it beats the model score on the test set. |
| `tools/iccprofiles.py` | Handmade Adobe RGB / sRGB ICC profiles for the viewer (Windows ships none that works). |
| `tools/weak_labels.py` | Free "the user chose this" labels from the Lightroom catalog and exports, any year. |
| `tools/activelearn.py` | Pairwise labelling loop and the learned taste ranker (**shelved**: did not beat single IQA scores). |
| `tools/README.md` | Usage for all of the above. |
| `experiments/`, `results/` | Measurement scripts and their outputs — kept on disk, **not versioned**. |
| `tmp/` | Scratch (gitignored). |

The repo root is also a Python venv (`Scripts\python.exe`) — the interpreter for everything.

## Status (2026-10-14)

The pipeline is built and runs end to end, and the daily workflow is `cull.py` → `category.py` →
`cull.py` → `viewer.py` (see `tools/README.md`). The tool does **rapid initial screening**, not
precise ranking: every scene is a portrait (full cull: near-duplicate groups, suggested deletes,
stars), or documentary / landscape (only out-of-focus frames are marked). Learning the user's
taste is shelved — on a random test set the learned ranker did not beat a single IQA score, and
off-the-shelf aesthetics scores were at chance. See `HANDOVER.md` §7–8.

The single most important technical result:

> The embedded RAW preview (1616×1080, read from a ~1.5 MB header) is good for **ranking and
> grouping** photos (IQA ρ 0.75–0.92 vs a full decode, burst grouping AUC 0.978), but it is **blind to
> slight misfocus** (no response below ~2 full-res px of blur) and **shifts absolute scores**,
> most of all on Lightroom-DNG previews (BRISQUE 1.84× on DNG, 1.05× on ARW).

Hence the architecture: **cheap preview pass over everything, real `rawpy` decode only for the
shortlist.** This inverts the intuitive "decode everything at small size" approach.
