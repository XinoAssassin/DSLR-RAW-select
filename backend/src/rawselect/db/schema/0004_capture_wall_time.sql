-- 0004_capture_wall_time.sql -- preserve camera capture wall-clock time and UTC offset.
--
-- Runs inside the migration runner's transaction: no BEGIN / COMMIT here.
--
-- PostgreSQL TIMESTAMPTZ normalizes photos.capture_time to UTC and discards the original camera
-- UTC offset (e.g. '+08:00'). In UTC Docker containers, reading capture_time back shifts the
-- displayed wall-clock shutter time. capture_wall_time keeps the exact ISO 8601 string produced
-- by ExifTool parsing (including original offset if present, or naive if absent). Legacy rows
-- where capture_wall_time IS NULL fall back to exif_meta.raw_tags at read time.

ALTER TABLE photos ADD COLUMN IF NOT EXISTS capture_wall_time TEXT;
