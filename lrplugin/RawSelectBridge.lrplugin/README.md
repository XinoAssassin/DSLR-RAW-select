# RawSelectBridge.lrplugin

Lightroom Classic plugin that pulls the confirmed rejects from `rawselect-server`, flags them
**Rejected (`X`, `pickStatus = -1`)** and gathers them in the collection **`AI_Rejects`**.
It writes no XMP and leaves develop settings alone, so it works the same on `.ARW` and `.DNG`.
It never deletes files: you do that in Lightroom, so the catalog never shows `!` missing-file photos.

## Install

1. Lightroom Classic → **File → Plug-in Manager… → Add** → pick this `RawSelectBridge.lrplugin` folder.
2. In the plugin's panel set:
   - **serverUrl** — `rawselect-server`, default `http://192.168.2.33:8780`.
   - **localDslrRoot** — where NAS `/mnt/data/Pictures/DSLR` is mounted on this machine,
     default `P:\DSLR` (Windows) or `/Volumes/Pictures/DSLR` (macOS). It must match the folder
     prefix of the photos in your catalog; the server's POSIX `target_rel_path`
     (e.g. `2025/2025-05-17/_NJS0001.DNG`) is joined onto it.

## Use

1. In the Web viewer, confirm rejects and add them to the Lightroom sync queue.
2. Lightroom → **Library → Plug-in Extras → 同步确认废片（标黑旗 X 并归入 AI_Rejects）**.
   - `GET /api/v1/lightroom/pending-rejects` fetches the queue.
   - Each path is looked up in the catalog; a `.DNG` that is not found falls back to the `.ARW`,
     and upper/lower-case extensions are both tried.
   - Matches are flagged `X` and added to `AI_Rejects` in one catalog write (undoable).
   - `POST /api/v1/lightroom/ack-rejects` with `{"ids": [...]}` marks the matched rows done;
     rows that were not found stay pending for the next run.
3. Open `AI_Rejects`, review, then press **Ctrl+Backspace** (macOS **Cmd+Delete**,
   *Delete Rejected Photos*) and choose **Delete from Disk**.

Re-running is harmless: flagging and adding to the collection are idempotent.

## Files

| File | Role |
|---|---|
| `Info.lua` | SDK manifest (SDK 11.0, minimum 10.0) |
| `PluginInfoProvider.lua` | Plug-in Manager settings panel |
| `Prefs.lua` | Preference defaults shared by the panel and the sync |
| `SyncRejects.lua` | The menu command |
| `RejectPaths.lua` | `localDslrRoot` + `target_rel_path` → local path candidates |
| `Json.lua` | Pure-Lua JSON (Lightroom's Lua 5.1 has none) |

Structural checks live in `backend/tests/test_lrplugin.py`.
