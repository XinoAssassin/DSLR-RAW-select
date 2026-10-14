# tools/rawscreener.py — usage

Single-file pipeline implementing stages S0..S8 of `HANDOVER.md` §6. State lives in one
SQLite index (`<cache>/index.sqlite`) plus a preview cache, so every stage is resumable and a
RAW file is never read twice.

## Interpreter

Use the **repo-root venv** (`E:\Develop\DSLR-RAW-select\Scripts\python.exe`). It has torch
cu128 (RTX 5080 / sm_120), rawpy, pyiqa, timm and lightgbm — everything under `tools/` runs in
it. See `ENVIRONMENT.md` for the verified versions.

```bash
PY=./Scripts/python.exe          # from the repo root
PYTHONUTF8=1 $PY tools/rawscreener.py report
```

## Paths (global flags, before the subcommand)

| Flag | Env var | Default |
|---|---|---|
| `--src` | `DSLR_SRC` | `D:\Pictures\DSLRs\2025` |
| `--cache` | `DSLR_CACHE` | `D:\rawscreen_cache` (index.sqlite + previews) |
| `--catalog` | `DSLR_LRCAT` | `C:\Users\phnjs\Pictures\Lightroom\Lightroom Catalog-v13-3.lrcat` |
| `--workers` | — | `6` |

The Lightroom catalog is opened **read-only** (`mode=ro&immutable=1`); it is safe while
Lightroom is running, and nothing is ever written back to it.

## Stage → command

| Stage | Command | What it does |
|---|---|---|
| S0 | `index [--shoot D] [--limit N]` | worklist + captureTime from the catalog (no NAS walk); keyed by basename, DNG is the identity/XMP target |
| S1/S2 | `preview [--limit N]` | header-only read of the embedded JPEG into the cache |
| S3 | `cv` | Laplacian variance, highlight/shadow clipping |
| S4 | `embed [--limit N] [--batch 16]` | DINOv2-S embeddings of previews |
| S4b | `bursts [--gap 2.0] [--cos 0.55]` | burst grouping by captureTime gap + cosine |
| S5 | `score wide` | nima / aesthetics on previews — ranks **within a burst** only |
| — | `finalize [--frac 0.15] [--global-frac]` | pick finalists per burst, rank in burst |
| S6 | `score final` | `rawpy` half_size re-read of finalists: focus + IQA |
| S7 | `vlm [--limit 20] [--model ...]` | placeholder, off by default; runs nothing yet |
| S8 | `xmp [--write] [--force] [--limit N]` | sidecars for finalists (dry run by default) |
| all | `run [--shoot D] [--limit N] [--frac 0.15] [--skip-final]` | index → preview → cv → embed → bursts → score wide → finalize → score final → report |
| — | `report` | counts, S6 funnel, top pick per burst |

## Typical session

```bash
$PY tools/rawscreener.py run --shoot 2025-05-17   # S0..S6, then prints the report
$PY tools/rawscreener.py report                   # re-print at any time
$PY tools/rawscreener.py xmp                      # dry run: lists what WOULD be written
$PY tools/rawscreener.py xmp --write              # actually write (read Known limitations first)
```

Then in Lightroom Classic: select the photos → **Metadata › Read Metadata from Files**.
Lightroom does not watch sidecars; it only reads them on import or on that command.

Note: the module docstring shows `xmp --dry-run`; that flag does not exist — dry run is the
default and `--write` turns it off.

## S6 is on by default — do not skip it

`run` always ends with the S6 half_size re-read. `--skip-final` exists but is discouraged:
the embedded preview is **blind to misfocus below ~1.5 full-res px** (measured focus
sensitivity at σ=1.0 full-res px: 0.350 on half_size vs 1.000 — i.e. no change — on the
preview). Without S6 the ranking is a sharpness-blind ordering. Preview scores also shift
absolute quality thresholds (BRISQUE 48.1 preview vs 20.8 full decode), so never threshold on
them — rank within bursts only.

## XMP safety

- Dry run unless `--write`. Writes go via `<file>.part` + atomic rename.
- An existing `<basename>.xmp` is **skipped** unless `--force`. The corpus already has 44
  Lightroom-written sidecars carrying full `crs:` develop settings — never `--force` over them.
- Rating: 5 + `Green` for the burst pick, 4 + `Yellow` for other finalists. This is a
  relative within-burst grade, not an absolute quality claim.

## Funnel / cost (A7R3, 42 MP)

| Step | Per file |
|---|---|
| Full ARW on disk | ~82 MB |
| S1 header read | ~1–1.5 MB read (0.6% of ARWs need a 4 MB / 16 MB escalation) |
| Cached preview | ~400 KB JPEG, 1616×1080 (ARW); LR DNG previews only 1024×683 |
| S6 half_size decode | ~0.3 s ARW / ~1.2 s DNG (full decode 1.2 / 2.1 s — no ranking gain) |

The preview is always taken from the ARW even when a DNG twin exists (larger, less processed).

## Known limitations

- **DNG targets do not use sidecars in Lightroom.** For DNG, Lightroom keeps metadata
  *inside* the DNG; a `.xmp` beside a DNG is non-standard. Adobe's rule (Thomas Knoll): a
  sidecar is attached to a DNG only if it has no `photoshop:SidecarForExtension` or that tag
  says `DNG`; users report LrC then reads it only if it is newer than the DNG. Our template
  has no such tag and is always newer, so **Read Metadata from Files on the DNG will take our
  sidecar as the complete metadata for that photo**.
- **Read Metadata from Files replaces, it does not merge.** Our XMP has no `crs:` develop
  settings, so on such a read Lightroom resets that photo's develop settings to defaults
  (recoverable from the History panel, but silent). The catalog DNGs in the corpus carry real
  edits (`crs:HasSettings="True"`, LrC 14.2).
- **ARW/DNG twins share one sidecar name.** `<base>.xmp` next to a twin is also the ARW's
  sidecar; the existing ones say `photoshop:SidecarForExtension="ARW"`. Catalog check: for
  twins in 2025-05-17 only the DNG is in the catalog.
- **Custom properties are in Adobe's `lr:` namespace** (`lr:burstScore` etc.) and
  `lr:hierarchicalSubject=""` is written as a simple attribute although it is an `rdf:Bag`.
  Both should be fixed (private namespace; omit the empty keyword field).
- Color labels match by **text** against the active Color Label Set; `Green`/`Yellow` work
  only with the Lightroom Default set (other sets / languages show a white label).
- Until the above is fixed, prefer `xmp --write` only on ARW-only shots, or use the dry-run
  list to apply ratings inside Lightroom.
- Most thresholds rest on n=24–426 images; treat them as provisional.

## Teaching it your taste — `features.py`, `weak_labels.py`, `activelearn.py`

The component scores do not encode the user's taste: on the 25 bursts that contain a frame
the user exported or individually edited, the equal-weight fused score puts that frame first
in 32% of bursts against 20% for a random pick (n=25, ±9 pts). So the fused score is learned
from the user's own pairwise decisions.

```bash
PY=./Scripts/python.exe
$PY tools/rawscreener.py --cache C run --shoot 2025-07-12   # S0..S6 for the shoot
$PY tools/features.py    --cache C                          # + topiq/musiq/clipiqa, half-size focus, faces
$PY tools/weak_labels.py --out C/weak_labels.json           # exports + individual edits (free labels)
$PY tools/activelearn.py --cache C --weak C/weak_labels.json prior          # baseline vs your picks
$PY tools/activelearn.py --cache C --weak C/weak_labels.json label --rounds 4
#   opens http://127.0.0.1:8765/ : ← left better, → right better, ↓ can't tell, s skip,
#   Backspace undo, click a point = 1:1 crops of both frames from the half-size decode
$PY tools/activelearn.py --cache C --weak C/weak_labels.json curve          # learning curve + plateau
$PY tools/activelearn.py --cache C --weak C/weak_labels.json fit            # write learned scores
```

- Every decision is stored in `index.sqlite` (`decisions`) the moment it is made; stopping
  early loses nothing, and `label` resumes where you left off.
- Pairs are within-burst only. Each batch mixes uniformly random pairs (50% for the first 100
  decisions, then 10%) with the pairs the model is least sure of: near-ties, component
  disagreement (e.g. sharp but weak aesthetics), bootstrap-committee spread. Pairs that decide
  a burst's pick count more.
- Model: linear pairwise logistic below 150 decisions, then linear vs LightGBM chosen by
  cross-validation. Weak labels enter as down-weighted pairs (`--weak-scale`, default 0.5;
  0 keeps them as an independent yardstick).
- **Budget (simulation, not your taste):** against synthetic users over 555 bursts with 10%
  random answers, the loop is within 2 pts of its plateau (~92% burst-pick accuracy) after
  ~300 decisions; random pairs reach only ~85% at 500. `curve` reports the real number from
  your own decisions: held-out accuracy on your latest 25% of answers plus pick stability.
