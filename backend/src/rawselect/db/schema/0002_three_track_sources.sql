-- 0002_three_track_sources.sql -- three-track pixel sources and job modes
-- (docs/architecture.md §5.2, §5.2b; docs/benchmarks.md §0, §1.4).
--
-- Runs inside the migration runner's transaction: no BEGIN / COMMIT here.
--
-- Display track: preview_orig_key / preview_srgb_key, sourced per display_source_kind.
-- Model track: model_preview_key, an sRGB copy of the embedded preview whenever its long side is
--   >= 640 px. It is never replaced by a half render, so the embedding models see one tone
--   (tone_family) across a burst even where the display track fell back to half_rendered.
-- Diagnostic track: the LibRaw half decode behind the focus crop, cull jobs only.

ALTER TABLE photos
    ADD COLUMN model_preview_key      TEXT,
    ADD COLUMN display_source_kind    TEXT,
    ADD COLUMN model_source_kind      TEXT,
    ADD COLUMN diagnostic_source_kind TEXT,
    ADD COLUMN tone_family            TEXT,
    -- rows built before this migration are pipeline 1; new rows default to 2
    ADD COLUMN preview_pipeline_ver   SMALLINT NOT NULL DEFAULT 1,
    ADD COLUMN raw_health             TEXT NOT NULL DEFAULT 'ok',
    ADD CONSTRAINT photos_display_source_kind_check
        CHECK (display_source_kind IN ('raw_native', 'dng_embedded', 'half_rendered')),
    ADD CONSTRAINT photos_model_source_kind_check
        CHECK (model_source_kind IN ('raw_native', 'dng_embedded', 'half_rendered')),
    ADD CONSTRAINT photos_diagnostic_source_kind_check
        CHECK (diagnostic_source_kind IN ('libraw_half', 'linear_dng_scaled_half',
                                          'skipped_unsupported', 'corrupt_raw')),
    ADD CONSTRAINT photos_tone_family_check
        CHECK (tone_family IN ('camera_arw', 'lr_dng', 'camera_other')),
    ADD CONSTRAINT photos_raw_health_check
        CHECK (raw_health IN ('ok', 'corrupt_raw', 'unsupported_raw'));

ALTER TABLE photos ALTER COLUMN preview_pipeline_ver SET DEFAULT 2;

-- unhealthy RAWs are few and are listed on their own
CREATE INDEX idx_photos_raw_health ON photos (raw_health) WHERE raw_health <> 'ok';

-- ---------------------------------------------------------------------------
-- jobs.mode: 'cull' runs the half decode and every focus / blur stage on a new shoot;
-- 'ingest_only' indexes an already culled library (previews + embeddings, no half decode).
-- ---------------------------------------------------------------------------
ALTER TABLE jobs
    ADD COLUMN mode TEXT NOT NULL DEFAULT 'cull',
    ADD CONSTRAINT jobs_mode_check CHECK (mode IN ('cull', 'ingest_only'));

-- ---------------------------------------------------------------------------
-- shoot_opts: per-shoot switches, e.g. (shoot, 'ignore_eyes', 'true').
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS shoot_opts (
    shoot TEXT NOT NULL,
    k     TEXT NOT NULL,
    v     TEXT NOT NULL,
    PRIMARY KEY (shoot, k)
);
