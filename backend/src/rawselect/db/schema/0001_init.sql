-- 0001_init.sql -- rawselect core schema (docs/architecture.md §5.3).
-- Target: PostgreSQL 17 + pgvector >= 0.7 (halfvec), image pgvector/pgvector:pg17.
--
-- rawselect.db.migrate runs this whole file inside one transaction and records the version in
-- schema_migrations itself, so do not add BEGIN / COMMIT or CREATE INDEX CONCURRENTLY here.
-- Text columns holding an enum of rawselect.common.types carry a CHECK with the same values.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- The migration runner creates this table before the first migration; IF NOT EXISTS keeps the
-- file runnable by hand (psql -f) as well.
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- photos: one row per logical photo. (rel_dir, stem) is the identity that survives the
-- Lightroom ARW -> DNG conversion (§5.1); the physical files hang off photo_files.
-- ---------------------------------------------------------------------------
CREATE TABLE photos (
    id                  BIGSERIAL PRIMARY KEY,
    shoot               TEXT NOT NULL,
    rel_dir             TEXT NOT NULL,              -- POSIX, relative to the media root
    stem                TEXT NOT NULL,              -- file name without extension
    capture_time        TIMESTAMPTZ,
    capture_epoch       DOUBLE PRECISION,
    orient              SMALLINT NOT NULL DEFAULT 0,
    preview_cs          TEXT,
    preview_source_kind TEXT,
    thumb_key           TEXT,
    preview_orig_key    TEXT,
    preview_srgb_key    TEXT,
    focus_crop_key      TEXT,
    focus_crop_box      JSONB,
    status              TEXT NOT NULL DEFAULT 'discovered',
    in_trash            BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (rel_dir, stem),
    CONSTRAINT photos_preview_cs_check
        CHECK (preview_cs IN ('adobe_rgb', 'srgb')),
    CONSTRAINT photos_preview_source_kind_check
        CHECK (preview_source_kind IN ('raw_native', 'dng_embedded', 'half_rendered'))
);

CREATE INDEX idx_photos_shoot ON photos (shoot);
CREATE INDEX idx_photos_capture_epoch ON photos (capture_epoch);
CREATE INDEX idx_photos_status ON photos (status);
CREATE INDEX idx_photos_in_trash ON photos (in_trash);

-- ---------------------------------------------------------------------------
-- photo_files: every physical file of a logical photo. A row is never deleted when its file
-- disappears, only flagged is_present = FALSE. trash_orig_rel_path is set while the file sits
-- in the soft-delete trash (rel_path then points into the trash directory).
-- ---------------------------------------------------------------------------
CREATE TABLE photo_files (
    id                  BIGSERIAL PRIMARY KEY,
    photo_id            BIGINT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    ext                 TEXT NOT NULL,              -- lower case, no dot
    rel_path            TEXT NOT NULL UNIQUE,
    file_kind           TEXT NOT NULL,
    size_bytes          BIGINT NOT NULL,
    mtime_epoch         DOUBLE PRECISION NOT NULL,
    is_present          BOOLEAN NOT NULL DEFAULT TRUE,
    trash_orig_rel_path TEXT,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT photo_files_file_kind_check
        CHECK (file_kind IN ('raw_native', 'dng_lr_or_native', 'companion_non_raw'))
);

CREATE INDEX idx_photo_files_photo_present ON photo_files (photo_id, is_present);
CREATE INDEX idx_photo_files_kind_present ON photo_files (file_kind, is_present);

-- ---------------------------------------------------------------------------
-- exif_meta: typed columns for what the pipeline filters and computes on (shutter_s feeds the
-- safe-shutter ratio); everything else ExifTool returned stays in raw_tags.
-- ---------------------------------------------------------------------------
CREATE TABLE exif_meta (
    photo_id        BIGINT PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    camera_make     TEXT,
    camera_model    TEXT,
    lens_model      TEXT,
    focal_length_mm DOUBLE PRECISION,
    focal_35mm      DOUBLE PRECISION,
    shutter_s       DOUBLE PRECISION,
    f_number        DOUBLE PRECISION,
    iso             INT,
    exposure_bias   DOUBLE PRECISION,
    gps_lat         DOUBLE PRECISION,
    gps_lon         DOUBLE PRECISION,
    gps_alt         DOUBLE PRECISION,
    raw_width       INT,
    raw_height      INT,
    raw_tags        JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX idx_exif_meta_camera_model ON exif_meta (camera_model);
CREATE INDEX idx_exif_meta_gps ON exif_meta (gps_lat, gps_lon) WHERE gps_lat IS NOT NULL;

-- ---------------------------------------------------------------------------
-- stage_states: idempotent incremental bookkeeping, one row per (photo, stage). A stage is
-- rerun when its version changes; failed rows are skipped until --retry-failed.
-- ---------------------------------------------------------------------------
CREATE TABLE stage_states (
    photo_id    BIGINT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    stage       TEXT NOT NULL,
    version     INT NOT NULL,
    backend     TEXT NOT NULL,
    status      TEXT NOT NULL,
    duration_ms INT,
    error       TEXT,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (photo_id, stage),
    CONSTRAINT stage_states_status_check
        CHECK (status IN ('ok', 'failed', 'skipped'))
);

CREATE INDEX idx_stage_states_stage_status ON stage_states (stage, status, version);

-- ---------------------------------------------------------------------------
-- embeddings: one vector per (photo, model). vec is an untyped halfvec so models of different
-- widths share the table; dim pins the width per row. backend records how the pixels were
-- decoded (cuda_nvjpeg vs cpu_cv2) -- the two drift apart and must never be mixed within one
-- model; meta('embed_backend:<model>') holds the stamp that the repository enforces.
--
-- The ANN index is per model, because HNSW needs a fixed dimension. The stage that owns a
-- model creates it in a later migration, in this form:
--   CREATE INDEX idx_embeddings_hnsw_<model> ON embeddings
--       USING hnsw ((vec::halfvec(768)) halfvec_cosine_ops) WHERE model = '<model>';
-- ---------------------------------------------------------------------------
CREATE TABLE embeddings (
    photo_id   BIGINT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    model      TEXT NOT NULL,
    version    TEXT NOT NULL,
    backend    TEXT NOT NULL,
    dim        INT NOT NULL,
    vec        halfvec NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (photo_id, model),
    CONSTRAINT embeddings_dim_check CHECK (dim > 0 AND vector_dims(vec) = dim)
);

CREATE INDEX idx_embeddings_model_backend ON embeddings (model, backend);

-- ---------------------------------------------------------------------------
-- faces: per-face measurements. bbox_norm is [x, y, w, h] as fractions of the image, and
-- width_ratio is face width over the image short side, so nothing depends on one sensor's
-- pixel count. thumb_gray feeds same-face matching across a burst; face_emb is reserved for
-- the M4 InsightFace (ArcFace) vertical.
-- ---------------------------------------------------------------------------
CREATE TABLE faces (
    id                BIGSERIAL PRIMARY KEY,
    photo_id          BIGINT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    face_idx          SMALLINT NOT NULL,
    bbox_norm         REAL[] NOT NULL,
    det_score         REAL NOT NULL,
    width_ratio       REAL NOT NULL,
    eye_sharpness_max REAL,
    eye_sharpness_min REAL,
    face_sharpness    REAL,
    blink_score       REAL,
    ear_min           REAL,
    gaze_offcenter    REAL,
    head_yaw          REAL,
    head_pitch        REAL,
    thumb_gray        BYTEA,
    face_emb          halfvec(512),
    UNIQUE (photo_id, face_idx),
    CONSTRAINT faces_bbox_norm_check CHECK (array_length(bbox_norm, 1) = 4)
);

-- ---------------------------------------------------------------------------
-- quality_metrics: one typed row per photo; experimental measurements go to extra first.
-- ---------------------------------------------------------------------------
CREATE TABLE quality_metrics (
    photo_id                   BIGINT PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    -- exposure of the embedded preview
    mean_prev                  DOUBLE PRECISION,
    clip_hi_prev               DOUBLE PRECISION,
    clip_lo_prev               DOUBLE PRECISION,
    -- sharpness on the LibRaw half_size decode
    lapvar_half_global         DOUBLE PRECISION,
    lapvar_tile_max            DOUBLE PRECISION,
    lapvar_tile_med            DOUBLE PRECISION,
    tile_max_cx                DOUBLE PRECISION,
    tile_max_cy                DOUBLE PRECISION,
    subject_mask_sharpness     DOUBLE PRECISION,
    subject_bg_sharpness_ratio DOUBLE PRECISION,
    -- motion blur / defocus
    directional_anisotropy     DOUBLE PRECISION,
    spectral_high_freq_ratio   DOUBLE PRECISION,
    safe_shutter_ratio         DOUBLE PRECISION,
    blur_model_score           DOUBLE PRECISION,
    defocus_model_score        DOUBLE PRECISION,
    -- general quality
    tech_iqa_score             DOUBLE PRECISION,
    aes_iqa_score              DOUBLE PRECISION,
    extra                      JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at                 TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- the columns the review UI filters and sorts on
CREATE INDEX idx_quality_metrics_subject_sharpness ON quality_metrics (subject_mask_sharpness);
CREATE INDEX idx_quality_metrics_blur_model ON quality_metrics (blur_model_score);
CREATE INDEX idx_quality_metrics_defocus_model ON quality_metrics (defocus_model_score);
CREATE INDEX idx_quality_metrics_tech_iqa ON quality_metrics (tech_iqa_score);

-- ---------------------------------------------------------------------------
-- cull_results: what the model concluded. The user's own decisions live in marks, and a
-- rerun of the cull stage never touches them.
-- ---------------------------------------------------------------------------
CREATE TABLE cull_results (
    photo_id        BIGINT PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    scene_id        TEXT,
    scene_category  TEXT,
    category_manual BOOLEAN NOT NULL DEFAULT FALSE,
    group_id        TEXT,
    tier            TEXT NOT NULL DEFAULT 'keep',
    deletable       BOOLEAN NOT NULL DEFAULT FALSE,
    stars           SMALLINT,
    quality_pct     REAL,
    reasons         TEXT[] NOT NULL DEFAULT '{}',
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT cull_results_tier_check
        CHECK (tier IN ('keep', 'reject_hard', 'reject_dup', 'review_suspect'))
);

CREATE INDEX idx_cull_results_scene ON cull_results (scene_id);
CREATE INDEX idx_cull_results_group ON cull_results (group_id);
CREATE INDEX idx_cull_results_tier ON cull_results (tier);
CREATE INDEX idx_cull_results_deletable ON cull_results (deletable);

-- ---------------------------------------------------------------------------
-- marks: the user's decisions. user_pick is 1 keep / -1 delete / 0 unmarked.
-- ---------------------------------------------------------------------------
CREATE TABLE marks (
    photo_id            BIGINT PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    user_pick           SMALLINT NOT NULL DEFAULT 0,
    user_stars          SMALLINT,
    accepted_suggestion BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT marks_user_pick_check CHECK (user_pick IN (-1, 0, 1))
);

-- ---------------------------------------------------------------------------
-- lr_sync_queue: confirmed rejects waiting for RawSelectBridge.lrplugin to flag them in
-- Lightroom (§6.3). At most one pending row per (photo, action); synced rows stay as history.
-- ---------------------------------------------------------------------------
CREATE TABLE lr_sync_queue (
    id              BIGSERIAL PRIMARY KEY,
    photo_id        BIGINT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    target_rel_path TEXT NOT NULL,
    action          TEXT NOT NULL DEFAULT 'reject_flag',
    queued_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    synced_at       TIMESTAMPTZ
);

CREATE UNIQUE INDEX idx_lr_sync_pending ON lr_sync_queue (photo_id, action) WHERE synced_at IS NULL;

-- ---------------------------------------------------------------------------
-- jobs: manually triggered scan / process batches (§5.2) and their progress.
-- ---------------------------------------------------------------------------
CREATE TABLE jobs (
    id            UUID PRIMARY KEY,
    job_type      TEXT NOT NULL,
    target_dir    TEXT,
    status        TEXT NOT NULL DEFAULT 'queued',
    stage_current TEXT,
    done_count    INT NOT NULL DEFAULT 0,
    total_count   INT NOT NULL DEFAULT 0,
    error         TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at    TIMESTAMPTZ,
    finished_at   TIMESTAMPTZ
);

CREATE INDEX idx_jobs_status_created ON jobs (status, created_at DESC);

-- ---------------------------------------------------------------------------
-- meta: small key/value stamps, e.g. 'embed_backend:<model>' -> 'cuda_nvjpeg'.
-- ---------------------------------------------------------------------------
CREATE TABLE meta (
    k          TEXT PRIMARY KEY,
    v          TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
