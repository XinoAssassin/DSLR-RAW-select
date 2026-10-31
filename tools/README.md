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
| S0 | `index [--shoot D] [--limit N]` | worklist + captureTime from the catalog (no NAS walk); keyed by (shoot, basename); for an ARW/DNG twin the DNG is the catalog identity, the pixels come from the ARW |
| S1/S2 | `preview [--limit N]` | header-only read of the embedded JPEG into the cache; also redoes rows whose extractor version is older, whose source file changed or whose preview is a 512×448 tile, and clears everything computed from the old pixels when they change |
| S3 | `cv` | Laplacian variance, highlight/shadow clipping |
| S4 | `embed [--limit N] [--batch 16] [--redo]` | DINOv2-S embeddings of previews; on CUDA decoded with nvJPEG and resized with cv2's Lanczos4 reproduced on the GPU (`--redo` re-embeds all, see "GPU decoding" below) |
| S4b | `bursts [--gap 2.0] [--cos 0.55]` | burst grouping by captureTime gap + cosine |
| S5 | `score wide` | nima / aesthetics on previews — ranks **within a burst** only |
| — | `finalize [--frac 0.15]` | finalists for S6: a budget of ceil(frac × in-burst frames), each burst keeping its best frame first — on this library the floor dominates (973 of 3,651 = 26.7% at 0.15) |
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

## GPU decoding (nvJPEG) and its one caveat

On CUDA, the stages that read cached previews and are not model-bound decode them with nvJPEG
(`torchvision.io.decode_jpeg`, shipped with the cu128 torchvision; nothing extra to install) and
keep the preprocessing on the GPU: S4 `embed` (4,968 previews 84 s -> 36 s) and `category.py`
(3,651 frames 86 s -> 19 s wall). Model-bound stages (S5, `features.py iqa`) still use cv2 —
there the decode is under 10% of the time.

nvJPEG decodes slightly differently from libjpeg-turbo (0.19 grey levels on average), so GPU
embeddings agree with CPU ones to cosine >= 0.998, not exactly, and a frame sitting on the 0.97
near-duplicate threshold can flip between "choose" and "keep" (0.4% of verdicts when the 2025-26
cache was migrated). **Do not mix the two paths in one index**: `meta('embed_path')` records which
one made the stored embeddings and `embed` warns before mixing. After a change of path:

```bash
$PY tools/rawscreener.py --cache C embed --redo && $PY tools/rawscreener.py --cache C bursts
$PY tools/cull.py --cache C run && $PY tools/category.py --cache C run --redo && $PY tools/cull.py --cache C run
$PY tools/qc.py --cache C run --shoot <each qc'd shoot>
```

Without CUDA both stages fall back to the CPU path (cv2 + Lanczos4 / PIL).

## S6 is on by default — do not skip it

`run` always ends with the S6 half_size re-read. `--skip-final` exists but is discouraged:
the embedded preview is **blind to slight misfocus** — native Laplacian on the preview does not
react until ~2 full-res px of blur (median ratio at σ=1.0: 0.350 on half_size vs 1.000 — no
change — on the preview; n=426). Without S6 the ranking is a sharpness-blind ordering. Preview
scores also shift absolute values, mostly on Lightroom-DNG previews (BRISQUE preview/full 1.84×
on DNG, 1.05× on ARW), so never threshold on them — rank within bursts only.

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
| S1 header read | 1.5 MB ARW / 2.5 MB DNG (0.6% of ARWs need a 4 MB / 16 MB escalation) |
| Cached preview | ~400 KB JPEG, 1616×1080 (ARW); LR DNG previews only 1024×683 (~70 KB) |
| S6 half_size decode | ~0.24 s ARW / ~1.2 s DNG (full decode 1.2 / 2.1 s — no ranking gain); decoded in `--workers` processes while the GPU scores (345 finalists: 140 s -> 34 s) |
| NAS | header reads 69 files/s with 16 threads (55 at 8, 13 serial); 13,075 previews in 297 s |

The preview is taken from the ARW when a DNG twin exists, for resolution; S0 finds the ARW on
disk even when only the DNG is in the catalog (455 such twins in 2025, all in 2025-05-17 — they
were scored on the DNG preview until 2026-10-15). (On 24 twins the DNG preview actually tracked
full-decode rankings slightly better for nima — provisional.) LR DNGs
also contain 512×448 JPEG *tiles*; the extractor skips any size that occurs 3+ times in a file.

## Working from the NAS

The catalog is the index, so point `--src` at the year folder of the catalog root (use forward
slashes in bash — backslashes before `$var` get eaten):

```bash
$PY tools/rawscreener.py --cache 'D:\rawscreen_nas' --src "P:/DSLR/2023" index --shoot 2023-07-21
$PY tools/rawscreener.py --cache 'D:\rawscreen_nas' --workers 16 preview   # then cv, embed, bursts, score wide
```

Skip `run` on the NAS: its S6 step reads every finalist's full file (38–82 MB) over the share.
Compute half-size features only for the bursts you need.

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
- Because of the above, `xmp` only writes beside **ARW-only shots**; finalists with a DNG (twin
  or DNG-only) are skipped and counted. The viewer's export lists are the way to act on those.
- Most thresholds rest on n=24–426 images; treat them as provisional.

## Rating and culling — `cull.py` + `viewer.py` (the main workflow)

Goal (user, 2026-10-14): rapid initial screening of **every** frame. Single shots are rated on
their own quality; inside bursts / near-duplicate groups the clearly worse frames are
auto-marked as deletable. Nothing is written to image files, sidecars or Lightroom.

```bash
PY=./Scripts/python.exe
# per shoot: rawscreener run (index/previews/embeddings), features.py (iqa + half + content)
$PY tools/cull.py   --cache C run                              # scenes, verdicts, stars, deletable
$PY tools/category.py --cache C run                            # portrait / documentary / landscape
$PY tools/cull.py   --cache C run                              # again, so verdicts follow the categories
$PY tools/cull.py   --cache C report --weak C/weak_labels.json # check against what you kept
$PY tools/viewer.py --cache C [--host 0.0.0.0] [--port 8770]  # review in the browser
```

**Scenes.** Frames chain into one scene while the capture gap is ≤ 60 s and the frame looks like
one of the previous few (DINOv2 cos ≥ 0.85). Inside a scene, frames at cos ≥ 0.97 form a
near-duplicate group. Frames with no comparable sibling are "single shots".

**Categories** (`tools/category.py`). Each scene is a *portrait*, *documentary* (street, stage,
events, group photos, still life) or *landscape*: CLIP ViT-B/16 zero-shot on the preview (best
prompt per category), then the majority of the scene. 57/60 right on 60 2025 frames labelled by
the agent (in-sample: the prompts were tuned on them; unchanged by the twin-preview fix; a
person-box rule got 51/60 — it called stage talks and group photos portraits). They route the cull:

| Category | What the cull does |
|---|---|
| portrait | everything below: near-duplicate groups, suggested deletes, eyes/exposure checks |
| documentary, landscape | **only out-of-focus frames are marked** (focus reject or focus check); no groups, no other flags |

A frame `category.py` has not seen yet is **uncategorised**: it gets the conservative treatment
(out-of-focus marks only) and `cull run` warns until you run cull → category → cull.

Stars and the N/100 score are shown for every category. A wrong category: press `K` in the viewer
on that scene (cycles portrait → documentary → landscape, stored as manual and never
overwritten); the shoot is re-culled at once. The category selector filters scenes.

**Model stars + score** (a hint — they track the user only moderately). The viewer shows e.g.
`★★★★☆ 78`: the **score N/100** is the frame's own quality (shoot percentile of topiq_nr +
musiq ×100); the **stars** are the recommendation, so a near-duplicate can score 80 and still
get 1★ 🗑 when its group has a clearly better frame.

| Stars | Meaning |
|---|---|
| 5 / 4 / 3 / 2 | own quality: shoot percentile of topiq_nr + musiq — top 10% / 35% / 70% / rest. Group members are capped one below their group's best (min 2) |
| 2 ⚠ check | single shot with a possible flaw (focus? eyes? exposure?) and nothing to compare it with — look, never auto-deleted |
| 1 🗑 | **suggested delete**: a confirmed flaw (much softer than a same-composition sibling, eyes closed while open in a sibling, or > 1 stop off the median brightness of its same-composition siblings — a rule that has never fired on 3,651 frames, because the half-decode brightness is auto-brightened by rawpy), or a group member whose score (quality − focus penalty) is ≥ 0.20 below the group's best |

Validation on 2025 (3,651 frames; 1,787 portrait / 663 documentary / 1,201 landscape, re-run
2026-10-15 after the twin-preview fix): 196 suggested deletes (5%) — before the category routing,
340 (9%); 0 of the user's 28 exported/edited frames among them (the margin was chosen to keep this
near zero, so it is a tuning constraint, not a test); where a suggestion hit one frame of a pair
the user judged, the user kept the other in 5/7 decided pairs (4/5 of them random test pairs —
the same pairs the score was selected on). Marking *every* non-best group member instead
hit 12 of 28 exported frames at chance agreement — the model cannot pick among near-equals.

**Viewer keys:** ←/→ frame, ↑/↓ scene, `P` pick, `X` reject, `U` clear (removes your mark, so
the model's suggestion applies again), `0`–`5` your stars (rating a frame that is on the delete
list only because you pressed `A` takes it off again — only `X` confirms a delete; stars on your
own reject keep it), `A` accept the model's delete suggestions for the scene (your own marks win;
accepted deletes follow the model, so a re-cull drops any it no longer suggests), `Z`/click 1:1
zoom from the half decode, `C` compare with the group's best, `G` next scene with a group, `F`
hide suggested deletes, `K` change the scene's category (re-culls the shoot with the thresholds of
your last `cull.py run`). Keys held with Ctrl/Alt/Cmd are ignored.
Exports: your picks, or the delete list (your rejects + suggestions you did not override) as
plain file paths; the delete list names **both** files of an ARW/DNG twin, the others name the
catalog identity (the DNG). Your marks live only in the index (table `marks`).

**Second-camera shoots.** When you are not the main photographer, the subjects look at someone
else, so downcast, averted or posed-closed eyes are normal. Per shoot:

```bash
$PY tools/cull.py --cache C opt --shoot 2026-10-18 --ignore-eyes on   # then: cull.py run --shoot ...
```

turns off the closed-eyes reject, the "eyes?" check and the eye-patch focus gate for that shoot,
and the viewer drops "eyes open" / "gaze to camera" from its breakdown. Other shoots are unaffected.

**Focus / exposure QC** (`tools/qc.py`, per shoot, after `features.py` incl. `content` and
`cull.py`). Flags portrait frames whose subject is out of focus or badly exposed, into table
`qc`; it never suggests deletes.

```bash
$PY tools/qc.py --cache C run --shoot 2026-10-18 [--list C/qc_2026-10-18.txt]
```

| Flag | Rule |
|---|---|
| 🔍 focus | largest face ≤ 0.30× as sharp as the **same face** in a same-shot sibling (same place ±0.08, size 0.8–1.25×, detection ≥ 0.85, look-alike thumbnail) |
| 🔍? focus? | 0.30–0.45×, or no sibling with that face and the face is far softer than faces of its size in the shoot (z ≤ −2) |
| ☀ exposure | frame **and** face both ≥ 0.7 stop off their same-shot siblings, same direction |
| ☀? exposure? | either ≥ 1 stop off, or ≥ 10% of the inner face clipped white |

Exposure is read from the camera preview, not the half decode (rawpy auto-brightens it).
In the viewer: the icon on the thumbnail (hover for the reason), the reason under the rating, a
*focus / exposure flags only* filter, and *export focus/exposure list* (tab-separated: kind,
name, path, reason). Calibrated by eye on one shoot — provisional.

**Breakdown panel.** Under each frame's rating: technical (topiq_nr + musiq), aesthetic
(NIMA + LAION), sharpness and face sharpness (shoot percentiles), exposure (penalised for blown
highlights and for being off the shoot's brightness), and for faces >= 250 px eyes open and gaze
to camera. **Explanation only** — measured against the user's random test pairs, none of them
beats the main score (aesthetic and portrait measures were at chance), so they do not change
the stars.

**Personal score** (`tools/personal.py`, or the viewer's *train personal score* button). Learns
from your own viewer marks: pairs inside a scene you rated differently (pick vs reject, or
different stars). Marks copied from the model with `A` are excluded. It is **shown only once you
have >= 100 such pairs AND it beats the model score on the random test set** (`label --test`);
otherwise the viewer says why it is off (`37 of 100 pairs`, `no random test pairs yet`, or
`test accuracy X% vs baseline Y%`). When on, the badge shows `personal N/100` (rank inside
the scene).

**Colour management.** The embedded previews carry no ICC profile; the RAW header says what
they are: the A7R3 ARWs here are **Adobe RGB** (EXIF ColorSpace uncalibrated + Interop R03),
Lightroom DNG previews are sRGB. `preview` records it (`photos.prev_cs`) and caches an sRGB copy
of each Adobe RGB preview, so all scoring sees correct sRGB (models are trained on sRGB);
`rawscreener.py colorspace` backfills old rows and, like a preview redo, clears every result
computed from the old pixels (bursts, finalists, features, persons, category except manual
labels, cull). The viewer sends Adobe RGB previews **unconverted, tagged Adobe RGB** and all
else tagged sRGB, so Edge/Chrome map them to the Windows display profile (`--display srgb`
converts everything instead). Windows has no usable Adobe RGB profile here, so
`tools/iccprofiles.py` builds one (verified against LittleCMS). Open `/colortest` in the viewer to
check the browser: leave `chrome://flags` → *Force color profile* on **Default**; HDR mode is not
required — what matters is that Windows has the right profile for the monitor.

Why not XnView: it reads RAW ratings only from `.xmp` sidecars beside the RAWs — the same files
Lightroom reads — so showing model ratings there would mean writing next to the originals.

## Teaching it your taste (shelved: on a random test set the learned ranker did not beat single IQA scores) — `features.py`, `weak_labels.py`, `activelearn.py`

The component scores do not encode the user's taste: the equal-weight fused score agrees with
the user's own pairwise decisions 47–49% of the time, and puts the frame the user exported first
in 32% of bursts against 20% for a random pick (n=25). So the score is learned from the user.

```bash
PY=./Scripts/python.exe
$PY tools/rawscreener.py --cache C run --shoot 2025-07-12          # S0..S6 for the shoot
$PY tools/features.py    --cache C --workers 12                    # iqa + half + content (focus, faces, eyes, gaze)
$PY tools/weak_labels.py --years all --out C/weak_labels.json      # individual edits + exports, all years
$PY tools/activelearn.py --cache C --weak C/weak_labels.json prior          # baseline vs your picks
$PY tools/activelearn.py --cache C --weak C/weak_labels.json label --rounds 6 --host 0.0.0.0
#   open http://<this-PC>:8765/ : ← left better, → right better, ↓ too similar (either is fine),
#   s skip, Backspace undo, click a point = 1:1 crops of both frames from the half-size decode
$PY tools/activelearn.py --cache C --weak C/weak_labels.json curve          # learning curve + plateau
$PY tools/activelearn.py --cache C --weak C/weak_labels.json fit            # write learned scores
```

### features.py stages

| Stage | Marker | Columns (all per frame, in table `features`) |
|---|---|---|
| `iqa` | `topiq_nr` | topiq_nr, musiq, clipiqa on the preview (GPU) |
| `half` | `half_ok`, `eyes_v` | half-size Laplacian focus (whole, 4×4 tiles, sharpest tile position), face count/size, face-crop focus, **eye-patch focus** (`lapvar_eye_max/min`), exposure clipping, subject-position proxy |
| `content` | `content_v`, `people_v` (3) | for the **largest** face ≥ 250 px — the same face the `half` stage's eye patches use: gaze, head yaw/pitch, blink, EAR (mediapipe FaceLandmarker); occluder proxy. Only the shelved companion / bystander columns use the focus-chosen subject |
| `person` | `pdet_v`, `person_v` | Keypoint R-CNN people on the preview (table `persons`), head sharpness on the half decode, main subject = person in focus, companions vs unrelated bystanders (`p_*`) |

`--stage all` (the default) runs `iqa` + `half` + `content`, and `half` and `content` share one
rawpy decode per frame (2026-10-18: 246 s -> 176 s, identical values); without
`tmp/face_landmarker.task` it skips `content` with a warning. `person` runs only when asked. Every stage is
resumable and writes its full column set on every run (NULL for what it did not compute).
Failures are recorded (`half_ok` / `content_v` / `pdet_v` / `person_v` = 0; iqa in
`meta['features_iqa_failed']`), skipped with a printed count, and retried only with
`--retry-failed`.

**Feature freeze (2026-10-14).** ~60 columns against 183 decided pairs. Both companion/bystander
heuristics are stored but **shelved** (`activelearn.SHELVED`, excluded from the model): the
face-based one picks the wrong main subject; the person-based one gets the main subject right in
8 of 12 hard cases but the companion/bystander split in only ~4 (group photos, shallow-focus
co-subjects, duplicate boxes, camera crews). Add a feature to the model only when `curve` on
many more decisions shows held-out accuracy move.

### weak_labels.py

`--years all` reads every catalog year. Bulk steps (the same develop step at the same second on
≥ 20 images, e.g. Auto on a whole folder) are not choices; individual edits and individual exports
are. 2025 picks appear only as exports in `D:\GoogleDrive\Lightroom_Output` (Apple workflow).
Immich is deliberately not a source.

### activelearn.py

- Every decision is stored in `index.sqlite` (`decisions`) the moment it is made; stopping
  early loses nothing, and `label` resumes where you left off.
- Pairs are within-burst only. Each batch mixes uniformly random pairs (50% for the first 100
  decisions, then 10%) with the pairs the model is least sure of: near-ties, component
  disagreement, bootstrap-committee spread. Pairs that decide a burst's pick count more.
- **Near-duplicates are not asked:** pairs with DINOv2 cosine ≥ 0.98 are skipped and the rest are
  weighted by the measured chance of a usable answer (the user answered "too similar" 79% of the
  time at ≥ 0.98, 2% below 0.95).
- **Left/right placement is random** per pair (the user favoured the right-hand frame 42/61).
- "Too similar" answers train as soft ties (target 0.5), never as test items.
- Model: linear pairwise logistic below 150 effective labelled pairs, then linear vs LightGBM by
  cross-validation. Weak labels enter as down-weighted pairs (`--weak-scale`, default 0.5; 0 keeps
  them as an independent yardstick).
- `--host 0.0.0.0` serves the page to the LAN (no authentication; default 127.0.0.1).
- **Measure progress on the fixed test set, not on the loop's own pairs.** The loop asks about
  the pairs the model finds hardest, so accuracy on those understates progress. Label a test set
  once with `label --test 60`: uniformly random within-burst pairs, never trained on or re-asked;
  `curve` and `fit` then report `acc_test` next to the unlabelled prior.
- The linear model chooses its L2 strength by 5-fold CV inside every fit, folded by burst so
  pairs sharing frames never straddle train and test; too-similar ties are trained on but never
  scored. (With pair-level folds heavy shrinkage had won; by burst the choice is l2=2 at 59%
  burst-CV accuracy — informational, the ranker is shelved.)
- **Budget:** the user agreed with themselves on 75% of repeated hard pairs, i.e. ~30% effectively
  random answers. Simulated at that noise, the loop plateaus around **500 decided pairs** (~83%
  burst-pick accuracy vs ~75% for random pairs). `curve` reports the real number from your answers.
