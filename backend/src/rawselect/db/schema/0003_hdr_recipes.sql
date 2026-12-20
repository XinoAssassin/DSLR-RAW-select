-- 0003_hdr_recipes.sql -- non-destructive per-photo HDR recipes (docs/hdr-export-plan.md §2.2, M4-B).
--
-- Runs inside the migration runner's transaction: no BEGIN / COMMIT here.
--
-- params is HdrRecipe.to_dict() (rawselect.imaging.hdr), clamped before it is written; preset
-- repeats its 'preset' key so presets can be counted without opening the JSON. The source RAW is
-- never touched: an export writes <RAWSELECT_HDR_EXPORT_DIR>/<shoot>/<stem>_hdr.jpg and records
-- it here (last_export_relpath is relative to the export dir).

CREATE TABLE IF NOT EXISTS hdr_recipes (
    photo_id            BIGINT PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    preset              TEXT,
    params              JSONB NOT NULL,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_exported_at    TIMESTAMPTZ,
    last_export_relpath TEXT
);
