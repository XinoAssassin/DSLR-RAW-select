"""Tests for rawselect.server.trash (soft delete, docs/architecture.md §6.3) and rawselect.cli.

The trash tests run on a tmp_path media root. The doctor tests run the real GPU probe and
check CUDA / nvJPEG when CUDA is available; the serve / worker / db tests stub the services."""
from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import pytest
import torch

import rawselect.db
import rawselect.server.trash as trash_mod
from rawselect import cli
from rawselect.server.trash import move_files_to_trash, restore_files_from_trash

TRASH_SOURCE = Path(trash_mod.__file__)
FORBIDDEN = {"unlink", "remove", "rmtree", "rmdir", "removedirs", "truncate"}


def _make(root: Path, rel: str, data: bytes = b"raw") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.fixture
def media(tmp_path: Path) -> Path:
    root = tmp_path / "dslr"
    _make(root, "2026/2026-12-06/_NJS0001.ARW", b"arw-1")
    _make(root, "2026/2026-12-06/_NJS0002.ARW", b"arw-2")
    _make(root, "2026/2026-12-06/_NJS0002.JPG", b"jpg-2")
    return root


# ---------------------------------------------------------------------------
# trash
# ---------------------------------------------------------------------------

def test_trash_round_trip(media: Path) -> None:
    rels = ["2026/2026-12-06/_NJS0001.ARW", "2026\\2026-12-06\\_NJS0002.JPG"]
    pairs = move_files_to_trash(media, rels)
    assert pairs == [
        ("2026/2026-12-06/_NJS0001.ARW", "_trash/2026/2026-12-06/_NJS0001.ARW"),
        ("2026/2026-12-06/_NJS0002.JPG", "_trash/2026/2026-12-06/_NJS0002.JPG"),
    ]
    assert not (media / "2026/2026-12-06/_NJS0001.ARW").exists()
    assert (media / "_trash/2026/2026-12-06/_NJS0001.ARW").read_bytes() == b"arw-1"
    assert (media / "2026/2026-12-06/_NJS0002.ARW").exists()      # the RAW beside it stays

    restored = restore_files_from_trash(media, pairs)
    assert restored == ["2026/2026-12-06/_NJS0001.ARW", "2026/2026-12-06/_NJS0002.JPG"]
    assert (media / "2026/2026-12-06/_NJS0001.ARW").read_bytes() == b"arw-1"
    assert (media / "2026/2026-12-06/_NJS0002.JPG").read_bytes() == b"jpg-2"
    assert not (media / "_trash/2026/2026-12-06/_NJS0001.ARW").exists()


def test_trash_custom_dirname(media: Path) -> None:
    pairs = move_files_to_trash(media, ["2026/2026-12-06/_NJS0001.ARW"], trash_dirname=".bin")
    assert pairs == [("2026/2026-12-06/_NJS0001.ARW", ".bin/2026/2026-12-06/_NJS0001.ARW")]
    assert restore_files_from_trash(media, pairs, trash_dirname=".bin") == [pairs[0][0]]


@pytest.mark.parametrize("bad", [
    "",
    "   ",
    "../outside.ARW",
    "2026/../../outside.ARW",
    "2026/2026-12-06/../../../outside.ARW",
    "/etc/passwd",
    "\\\\server\\share\\x.ARW",
    "C:/Windows/win.ini",
    "C:relative.ARW",
])
def test_move_rejects_bad_paths(media: Path, bad: str) -> None:
    before = sorted(p.relative_to(media) for p in media.rglob("*"))
    with pytest.raises(ValueError):
        move_files_to_trash(media, [bad])
    assert sorted(p.relative_to(media) for p in media.rglob("*")) == before


def test_move_rejects_traversal_to_sibling(media: Path) -> None:
    outside = _make(media.parent, "outside.ARW", b"keep me")
    with pytest.raises(ValueError, match="traversal"):
        move_files_to_trash(media, ["../outside.ARW"])
    assert outside.read_bytes() == b"keep me"
    assert not (media / "_trash").exists()


@pytest.mark.parametrize("rel", ["_trash/2026/x.ARW", "_trash", "./_trash/a.ARW", "_TRASH/a.ARW"])
def test_move_rejects_trash_into_trash(media: Path, rel: str) -> None:
    _make(media, "_trash/2026/x.ARW")
    _make(media, "_trash/a.ARW")
    if rel.startswith("_TRASH") and sys.platform != "win32":
        pytest.skip("case-sensitive file system: _TRASH is a different folder")
    with pytest.raises(ValueError, match="inside _trash"):
        move_files_to_trash(media, [rel])
    assert (media / "_trash/2026/x.ARW").exists()
    assert not (media / "_trash/_trash").exists()


def test_move_refuses_existing_trash_target(media: Path) -> None:
    _make(media, "_trash/2026/2026-12-06/_NJS0001.ARW", b"older reject")
    with pytest.raises(FileExistsError):
        move_files_to_trash(media, ["2026/2026-12-06/_NJS0001.ARW"])
    assert (media / "2026/2026-12-06/_NJS0001.ARW").read_bytes() == b"arw-1"
    assert (media / "_trash/2026/2026-12-06/_NJS0001.ARW").read_bytes() == b"older reject"


def test_move_batch_is_all_or_nothing(media: Path) -> None:
    rels = ["2026/2026-12-06/_NJS0001.ARW", "2026/2026-12-06/missing.ARW"]
    with pytest.raises(FileNotFoundError):
        move_files_to_trash(media, rels)
    assert (media / "2026/2026-12-06/_NJS0001.ARW").exists()
    assert not (media / "_trash").exists()

    with pytest.raises(ValueError, match="two files"):
        move_files_to_trash(media, ["2026/2026-12-06/_NJS0001.ARW",
                                    "2026\\2026-12-06\\_NJS0001.ARW"])
    assert (media / "2026/2026-12-06/_NJS0001.ARW").exists()


def test_move_rolls_back_when_a_move_fails(media: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_replace = trash_mod.os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise PermissionError("file is open in another program")
        return real_replace(src, dst)

    monkeypatch.setattr(trash_mod.os, "replace", flaky_replace)
    with pytest.raises(PermissionError):
        move_files_to_trash(media, ["2026/2026-12-06/_NJS0001.ARW",
                                    "2026/2026-12-06/_NJS0002.ARW"])
    assert (media / "2026/2026-12-06/_NJS0001.ARW").read_bytes() == b"arw-1"
    assert (media / "2026/2026-12-06/_NJS0002.ARW").read_bytes() == b"arw-2"
    assert not (media / "_trash/2026/2026-12-06/_NJS0001.ARW").exists()


def test_move_rejects_directories(media: Path) -> None:
    with pytest.raises(FileNotFoundError):
        move_files_to_trash(media, ["2026/2026-12-06"])
    assert (media / "2026/2026-12-06/_NJS0001.ARW").exists()


def test_restore_refuses_to_clobber(media: Path) -> None:
    pairs = move_files_to_trash(media, ["2026/2026-12-06/_NJS0001.ARW"])
    _make(media, "2026/2026-12-06/_NJS0001.ARW", b"new file with the same name")
    with pytest.raises(FileExistsError):
        restore_files_from_trash(media, pairs)
    assert (media / "2026/2026-12-06/_NJS0001.ARW").read_bytes() == b"new file with the same name"
    assert (media / "_trash/2026/2026-12-06/_NJS0001.ARW").read_bytes() == b"arw-1"


@pytest.mark.parametrize("pair", [
    ("2026/a.ARW", "2026/2026-12-06/_NJS0001.ARW"),          # source not in the trash
    ("2026/a.ARW", "_trash"),                                # the trash folder itself
    ("2026/a.ARW", "_trash/../2026/2026-12-06/_NJS0001.ARW"),
    ("2026/a.ARW", "/_trash/x.ARW"),
    ("_trash/a.ARW", "_trash/2026/2026-12-06/_NJS0001.ARW"),  # destination in the trash
    ("../a.ARW", "_trash/2026/2026-12-06/_NJS0001.ARW"),
    ("", "_trash/2026/2026-12-06/_NJS0001.ARW"),
])
def test_restore_rejects_bad_pairs(media: Path, pair: tuple[str, str]) -> None:
    move_files_to_trash(media, ["2026/2026-12-06/_NJS0001.ARW"])
    with pytest.raises(ValueError):
        restore_files_from_trash(media, [pair])
    assert (media / "_trash/2026/2026-12-06/_NJS0001.ARW").read_bytes() == b"arw-1"
    assert not (media / "2026/a.ARW").exists()


def test_restore_missing_trash_file(media: Path) -> None:
    with pytest.raises(FileNotFoundError):
        restore_files_from_trash(media, [("2026/x.ARW", "_trash/2026/x.ARW")])


@pytest.mark.parametrize("name", ["", "..", "a/b", "a\\b", "C:"])
def test_bad_trash_dirname(media: Path, name: str) -> None:
    with pytest.raises(ValueError, match="trash_dirname"):
        move_files_to_trash(media, ["2026/2026-12-06/_NJS0001.ARW"], trash_dirname=name)


def test_trash_source_never_deletes() -> None:
    """Soft delete may only rename: no unlink / remove / rmtree anywhere in the module."""
    src = TRASH_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(src)
    names: set[str] = set()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            names.update(a.name for a in node.names)
    assert not names & FORBIDDEN, names & FORBIDDEN
    assert "shutil" not in imported
    for word in ("unlink", "rmtree", "remove("):
        assert word not in src
    calls = {n.func.attr for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert "replace" in calls


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------

def _check_compute(compute: dict) -> None:
    assert "error" not in compute
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; CPU-only report checked")
    assert compute["cuda_available"] is True
    assert compute["device_arch_supported"] is True
    assert compute["nvjpeg_available"] is True, compute["nvjpeg_error"]


def test_doctor_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["doctor", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["python"].startswith("3.12")
    for label in ("rawpy", "Pillow", "cv2", "psycopg", "pgvector", "redis", "fastapi"):
        assert report["packages"][label]["ok"], report["packages"][label]
        assert report["packages"][label]["version"]
    assert set(report["directories"]) == {"media_root", "thumbs_dir", "previews_dir",
                                          "models_dir"}
    assert "path" in report["exiftool"]
    assert "rawselect:rawselect@" not in report["settings"]["db_url"]   # password redacted
    _check_compute(report["compute"])


def test_doctor_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    for heading in ("python", "exiftool", "packages", "directories", "compute", "nvJPEG"):
        assert heading in out
    if torch.cuda.is_available():
        assert "nvJPEG      ok" in out
        assert torch.cuda.get_device_name(0) in out


def test_redact_url() -> None:
    assert cli._redact_url("postgresql://u:secret@db:5432/x") == "postgresql://u:***@db:5432/x"
    assert cli._redact_url("redis://localhost:6379/0") == "redis://localhost:6379/0"


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    assert "doctor" in capsys.readouterr().err


def test_db_migrate(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen = []
    monkeypatch.setattr(rawselect.db, "migrate_database",
                        lambda url: seen.append(url) or ["0001_init"])
    monkeypatch.setenv("RAWSELECT_DB_URL", "postgresql://a:b@h/d")
    cli.get_settings.cache_clear()
    try:
        assert cli.main(["db", "migrate"]) == 0
    finally:
        cli.get_settings.cache_clear()
    assert seen == ["postgresql://a:b@h/d"]
    assert "0001_init" in capsys.readouterr().out


def _fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs) -> None:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)


def test_serve_and_ml_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: runs.append((app, kw)))
    _fake_module(monkeypatch, "rawselect.server.app",
                 create_server_app=lambda settings, web_dist_dir=None: ("server", settings))
    _fake_module(monkeypatch, "rawselect.ml_service.app",
                 create_ml_app=lambda settings: ("ml_in_process", settings))
    _fake_module(monkeypatch, "rawselect.ml_service.supervisor",
                 create_ml_supervisor_app=lambda settings: ("ml_supervisor", settings))

    cli.get_settings.cache_clear()
    try:
        assert cli.main(["serve", "--port", "9000"]) == 0
        assert cli.main(["ml-serve"]) == 0
        assert cli.main(["ml-serve", "--in-process", "--port", "8002"]) == 0
        assert cli.main(["serve"]) == 0
        monkeypatch.setenv("RAWSELECT_ML_IDLE_UNLOAD_S", "0")
        cli.get_settings.cache_clear()
        assert cli.main(["ml-serve"]) == 0
    finally:
        cli.get_settings.cache_clear()
    assert [(app[0], kw["host"], kw["port"]) for app, kw in runs] == [
        ("server", "0.0.0.0", 9000),
        ("ml_supervisor", "0.0.0.0", 8001),
        ("ml_in_process", "0.0.0.0", 8002),
        ("server", "0.0.0.0", 8780),
        ("ml_in_process", "0.0.0.0", 8001),
    ]


def test_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    loops: list = []
    supervisors: list = []
    _fake_module(monkeypatch, "rawselect.worker")
    _fake_module(monkeypatch, "rawselect.worker.runner", run_worker_loop=loops.append)
    _fake_module(monkeypatch, "rawselect.worker_supervisor",
                 run_worker_supervisor=supervisors.append)

    cli.get_settings.cache_clear()
    try:
        assert cli.main(["worker"]) == 0
        assert cli.main(["worker", "--in-process"]) == 0
        monkeypatch.setenv("RAWSELECT_WORKER_IDLE_RELEASE_S", "0")
        cli.get_settings.cache_clear()
        assert cli.main(["worker"]) == 0
    finally:
        cli.get_settings.cache_clear()
    assert len(supervisors) == 1 and supervisors[0].trash_dirname == "_trash"
    assert len(loops) == 2 and loops[0].trash_dirname == "_trash"
