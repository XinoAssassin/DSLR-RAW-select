"""`rawselect` management CLI: doctor, db migrate, serve, worker, ml-serve, hdr-render.

Heavy imports (torch, uvicorn, the FastAPI apps, psycopg) happen inside the subcommand that
needs them, so `rawselect doctor` still reports on a box where one of them is broken."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from rawselect.common import Settings, configure_console_utf8, get_settings, setup_logging

# (label, import name, distribution name)
_PACKAGES = [
    ("rawpy", "rawpy", "rawpy"),
    ("Pillow", "PIL", "Pillow"),
    ("cv2", "cv2", "opencv-python-headless"),
    ("psycopg", "psycopg", "psycopg"),
    ("pgvector", "pgvector", "pgvector"),
    ("redis", "redis", "redis"),
    ("fastapi", "fastapi", "fastapi"),
]

# cli.py -> rawselect -> src -> backend -> the repo checkout
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _redact_url(url: str) -> str:
    """Hide the password in 'scheme://user:password@host/db', so doctor output can be shared."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<unparseable>"
    if parts.password is None:
        return url
    netloc = f"{parts.username or ''}:***@{parts.hostname or ''}"
    if parts.port is not None:
        netloc += f":{parts.port}"
    return urlunsplit(parts._replace(netloc=netloc))


def _package_version(module: str, dist: str) -> dict[str, Any]:
    try:
        mod = importlib.import_module(module)
    except Exception as e:
        return {"ok": False, "version": None, "error": f"{type(e).__name__}: {e}"}
    version = getattr(mod, "__version__", None)
    if version is None:
        try:
            version = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    return {"ok": True, "version": str(version) if version is not None else None}


def _exiftool_report() -> dict[str, Any]:
    path = shutil.which("exiftool")
    info: dict[str, Any] = {"ok": path is not None, "path": path, "version": None}
    if path is None:
        return info
    try:
        out = subprocess.run([path, "-ver"], capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=15, check=True)
        info["version"] = out.stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        info.update(ok=False, error=f"{type(e).__name__}: {e}")
    return info


def _dir_report(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_dir": path.is_dir(),
        "readable": os.access(path, os.R_OK),
        "writable": os.access(path, os.W_OK),
    }


def collect_doctor_report(settings: Settings | None = None) -> dict[str, Any]:
    """Interpreter, tools, package versions, configured endpoints and directories, and the
    GPU probe of rawselect-ml. Read-only and never raises for a missing component."""
    settings = settings or get_settings()
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "exiftool": _exiftool_report(),
        "packages": {label: _package_version(mod, dist) for label, mod, dist in _PACKAGES},
        "settings": {
            "db_url": _redact_url(settings.db_url),
            "valkey_url": _redact_url(settings.valkey_url),
            "ml_service_url": settings.ml_service_url,
            "trash_dirname": settings.trash_dirname,
            "web_dist_dir": str(settings.web_dist_dir) if settings.web_dist_dir else None,
            "prefer_nvjpeg": settings.prefer_nvjpeg,
            "gpu_memory_fraction": settings.gpu_memory_fraction,
        },
        "directories": {
            name: _dir_report(getattr(settings, name))
            for name in ("media_root", "thumbs_dir", "previews_dir", "models_dir")
        },
    }
    try:
        from rawselect.ml_service.gpu_manager import probe_compute_environment
    except Exception as e:
        report["compute"] = {"error": f"{type(e).__name__}: {e}"}
    else:
        report["compute"] = probe_compute_environment()
    return report


def _yes(flag: Any) -> str:
    return "ok" if flag else "MISSING"


def _print_doctor(report: dict[str, Any]) -> None:
    print(f"python      {report['python']}  ({report['python_executable']})")
    print(f"platform    {report['platform']}")
    ex = report["exiftool"]
    exiftool = f"{_yes(ex['ok'])}  {ex.get('version') or ''} {ex.get('path') or ''}"
    print(f"exiftool    {exiftool.rstrip()}")
    print("packages")
    for label, p in report["packages"].items():
        print(f"  {label:<10}{p['version'] if p['ok'] else 'MISSING  ' + p['error']}")
    print("settings")
    for key, value in report["settings"].items():
        print(f"  {key:<20}{value}")
    print("directories")
    for name, d in report["directories"].items():
        state = ("ok" if d["is_dir"] else "not a directory") if d["exists"] else "missing"
        rw = ("r" if d["readable"] else "-") + ("w" if d["writable"] else "-")
        print(f"  {name:<14}{state:<16}{rw}  {d['path']}")
    c = report["compute"]
    print("compute")
    if "error" in c:
        print(f"  probe failed: {c['error']}")
        return
    print(f"  torch       {c.get('torch')}  cuda {c.get('cuda_version')}  "
          f"available={c.get('cuda_available')}")
    if c.get("cuda_available"):
        print(f"  device      {c.get('device_name')}  {c.get('device_capability')}  "
              f"{c.get('vram_total_mib')} MiB  arch supported={c.get('device_arch_supported')}")
    nvjpeg = "ok" if c.get("nvjpeg_available") else f"unavailable ({c.get('nvjpeg_error')})"
    print(f"  nvJPEG      {nvjpeg}")
    print(f"  onnxruntime {c.get('onnxruntime')}  {', '.join(c.get('onnxruntime_providers', []))}")
    print(f"  opencv      {(c.get('opencv') or {}).get('version')}")


def _cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    report = collect_doctor_report(settings)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        _print_doctor(report)
    return 0


def _cmd_db_migrate(args: argparse.Namespace, settings: Settings) -> int:
    import psycopg

    from rawselect.db import migrate_database

    setup_logging(settings.log_level, service="cli")
    try:
        applied = migrate_database(settings.db_url)
    except psycopg.Error as e:
        print(f"migration failed ({_redact_url(settings.db_url)}): {e}", file=sys.stderr)
        return 1
    print(f"applied {len(applied)} migration(s): {', '.join(applied)}" if applied
          else "database schema is up to date")
    return 0


def _resolve_web_dist_dir(settings: Settings, repo_root: Path | None = None) -> Path | None:
    """settings.web_dist_dir (RAWSELECT_WEB_DIST_DIR) when set; else the repo checkout's
    web/dist once `pnpm run build` has produced its index.html; else None (M0 control page)."""
    if settings.web_dist_dir is not None:
        return settings.web_dist_dir
    candidate = (repo_root or _REPO_ROOT) / "web" / "dist"
    return candidate if (candidate / "index.html").is_file() else None


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from rawselect.server.app import create_server_app

    setup_logging(settings.log_level, service="server")
    app = create_server_app(settings, web_dist_dir=_resolve_web_dist_dir(settings))
    uvicorn.run(app, host=args.host, port=args.port, log_level=settings.log_level.lower())
    return 0


def _cmd_worker(args: argparse.Namespace, settings: Settings) -> int:
    setup_logging(settings.log_level, service="worker")
    if not args.in_process and settings.worker_idle_release_s > 0:
        from rawselect.worker_supervisor import run_worker_supervisor

        run_worker_supervisor(settings)
    else:
        from rawselect.worker.runner import run_worker_loop

        run_worker_loop(settings)
    return 0


def _cmd_ml_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    setup_logging(settings.log_level, service="ml")
    if not args.in_process and settings.ml_idle_unload_s > 0:
        from rawselect.ml_service.supervisor import create_ml_supervisor_app

        app = create_ml_supervisor_app(settings)
    else:
        from rawselect.ml_service.app import create_ml_app

        app = create_ml_app(settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level=settings.log_level.lower())
    return 0


# (--option, HdrRecipe field) overriding the preset
_HDR_OVERRIDES = (("exposure", "exposure_ev"), ("headroom", "hdr_headroom_ev"),
                  ("highlights", "highlights"), ("shadows", "shadows"),
                  ("contrast", "contrast"), ("saturation", "saturation"))


def _cmd_hdr_render(args: argparse.Namespace, settings: Settings) -> int:
    import dataclasses
    import time

    from rawselect.imaging import hdr
    from rawselect.imaging.raw_decoder import RawDecodeError

    src, out = Path(args.input), Path(args.output)
    if not src.is_file():
        print(f"no such file: {src}", file=sys.stderr)
        return 1
    if out.resolve() == src.resolve():
        print("refusing to overwrite the input RAW", file=sys.stderr)
        return 1
    if not 1 <= args.quality <= 100:
        print(f"--quality must be 1..100, got {args.quality}", file=sys.stderr)
        return 1
    recipe = hdr.HDR_PRESETS[args.preset] if args.preset else hdr.HdrRecipe()
    overrides = {field: getattr(args, opt) for opt, field in _HDR_OVERRIDES
                 if getattr(args, opt) is not None}
    recipe = dataclasses.replace(recipe, **overrides).clamped()

    t0 = time.perf_counter()
    try:
        decoded = hdr.decode_linear_raw(src, half_size=args.half,
                                        max_long_side=args.max_long_side)
    except RawDecodeError as e:
        print(f"decode failed: {e}", file=sys.stderr)
        return 1
    exif = None if args.no_exif else hdr.read_capture_exif(src, decoded.width, decoded.height)
    data, meta = hdr.render_hdr_jpeg(decoded, recipe, quality=args.quality, exif=exif)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    elapsed = time.perf_counter() - t0
    print(f"{decoded.width}x{decoded.height}  base_gain {decoded.base_gain:.3f}  "
          f"peak_linear {decoded.peak_linear:.3f}  gain_map_max {meta.gain_map_max:+.2f} EV  "
          f"{len(data) / 1024:.0f} KB  {elapsed:.2f} s")
    print(f"recipe      {json.dumps(recipe.to_dict(), ensure_ascii=False)}")
    print(f"exif        {'copied' if exif else 'none'}")
    print(f"output      {out}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rawselect", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("doctor", help="report interpreter, packages, directories and GPU")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("db", help="database maintenance")
    db_sub = p.add_subparsers(dest="db_command", metavar="DB_COMMAND")
    db_sub.add_parser("migrate", help="apply pending SQL migrations").set_defaults(
        func=_cmd_db_migrate)

    p = sub.add_parser("serve", help="run rawselect-server (API + web UI)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8780)
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("worker", help="run the rawselect-worker job loop")
    p.add_argument("--in-process", action="store_true",
                   help="run jobs directly in this process without subprocess isolation")
    p.set_defaults(func=_cmd_worker)

    p = sub.add_parser("ml-serve", help="run the rawselect-ml inference service")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--in-process", action="store_true",
                   help="load models directly in this process without subprocess isolation")
    p.set_defaults(func=_cmd_ml_serve)

    p = sub.add_parser("hdr-render", help="render one RAW to an Ultra HDR gain-map JPEG")
    p.add_argument("input", help="RAW / DNG file (only read)")
    p.add_argument("-o", "--output", required=True, help="output .jpg path")
    p.add_argument("--preset", choices=["natural", "vivid_daylight", "night_neon"])
    p.add_argument("--exposure", type=float, help="exposure in EV (-3..3)")
    p.add_argument("--headroom", type=float, help="HDR headroom in EV above SDR white (0.5..4)")
    p.add_argument("--highlights", type=float, help="-1..1")
    p.add_argument("--shadows", type=float, help="-1..1")
    p.add_argument("--contrast", type=float, help="-0.5..0.5")
    p.add_argument("--saturation", type=float, help="-0.5..0.5")
    p.add_argument("--half", action="store_true", help="half-size decode (fast)")
    p.add_argument("--max-long-side", type=int, help="downscale to this long side")
    p.add_argument("--quality", type=int, default=92, help="JPEG quality of the SDR base")
    p.add_argument("--no-exif", action="store_true", help="do not copy the capture EXIF/GPS")
    p.set_defaults(func=_cmd_hdr_render)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    parser = _build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:   # bare `rawselect` or `rawselect db`
        parser.print_help(sys.stderr)
        return 2
    return int(func(args, get_settings()) or 0)


if __name__ == "__main__":
    sys.exit(main())
