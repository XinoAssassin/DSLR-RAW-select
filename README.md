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
| [`PROMPTS.md`](PROMPTS.md) | Ready-to-paste English prompts to start a fresh session, in dependency order. |
| [`requirements.txt`](requirements.txt) | Python deps, with the cu128 caveat spelled out. |

## Layout

| Path | Contents |
|---|---|
| `tools/rawscreener.py` | The pipeline, stages S0–S8 (catalog → header previews → cache → CV → embeddings/bursts → IQA → half-size re-read → XMP). |
| `tools/features.py` | Per-frame component scores for the ranker (IQA, half-size focus incl. eye patches, faces, gaze/pose, people). |
| `tools/weak_labels.py` | Free "the user chose this" labels from the Lightroom catalog and exports, any year. |
| `tools/activelearn.py` | Active-learning loop: asks the user about uncertain pairs, learns their taste. |
| `tools/README.md` | Usage for all of the above. |
| `experiments/`, `results/` | Measurement scripts and their outputs — kept on disk, **not versioned**. |
| `tmp/` | Scratch (gitignored). |

The repo root is also a Python venv (`Scripts\python.exe`) — the interpreter for everything.

## Status (2026-10-14)

The pipeline is built and runs end to end. The open problem is the user's taste: none of the
off-the-shelf quality scores predicts which frames the user keeps (fused score 47–49% on their own
decisions), so the ranking is being learned from the user's pairwise decisions plus catalog
edits/exports across 2021–2025. See `HANDOVER.md` §7–8.

The single most important technical result:

> The embedded RAW preview (1616×1080, read from a ~1.5 MB header) is good for **ranking and
> grouping** photos (IQA ρ 0.82–0.92 vs a full decode, burst grouping AUC 0.978), but it is **blind to
> slight misfocus** (no response below ~2 full-res px of blur) and **shifts absolute scores**,
> most of all on Lightroom-DNG previews (BRISQUE 1.84× on DNG, 1.05× on ARW).

Hence the architecture: **cheap preview pass over everything, real `rawpy` decode only for the
shortlist.** This inverts the intuitive "decode everything at small size" approach.
