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
| `experiments/` | Scripts that produced the results. `build.py` regenerates the paired dataset. |
| `results/` | Raw JSON outputs — `meta.json`, `iqa_cap1024.json`. |
| `tools/` | (empty) intended home for the production pipeline. |

## Status

Exploratory phase complete; **no production code written yet**.

The single most important result, in one line:

> The embedded RAW preview (1616×1080, read from a ~1–2 MB header) is near-lossless for **ranking**
> photos — DINOv2 embedding AUC 0.961 vs 0.933 on a full decode — but it is **blind to slight
> misfocus** and **shifts absolute quality thresholds** (BRISQUE 48.1 vs 20.8).

Hence the architecture: **cheap preview pass over everything, real `rawpy` decode only for the
shortlist.** This inverts the intuitive "decode everything at small size" approach.
