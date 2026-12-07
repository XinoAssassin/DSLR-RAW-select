"""rawselect-server serving the built Darkroom SPA (web/dist) beside the M0 control page.

A fake dist directory under tmp_path stands in for `pnpm run build`; no store or broker is
needed, so the app runs on in-memory ones and TestClient never starts PostgreSQL / Valkey."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rawselect import cli
from rawselect.common import Settings
from rawselect.queue import InMemoryJobBroker
from rawselect.server.app import IMMUTABLE_CACHE, INDEX_HTML, create_server_app
from rawselect.worker import InMemoryM0Store

SPA_HTML = '<!doctype html><html><head><script src="/assets/index-abc123.js"></script></head>' \
           '<body><div id="root"></div></body></html>'
JS = b"console.log('darkroom');\n"
NO_ENV = Settings(web_dist_dir=None)     # immune to a RAWSELECT_WEB_DIST_DIR in the shell


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    d = tmp_path / "web" / "dist"
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text(SPA_HTML, encoding="utf-8")
    (d / "assets" / "index-abc123.js").write_bytes(JS)
    (d / "assets" / "index-def456.css").write_text("body{margin:0}", encoding="utf-8")
    (d / "favicon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>",
                                   encoding="utf-8")
    (tmp_path / "secret.txt").write_text("not for you", encoding="utf-8")
    (d / "secret-in-dist.txt").write_text("outside assets/", encoding="utf-8")
    return d


def _client(tmp_path: Path, web_dist_dir: Path | None = None,
            settings_dist: Path | None = None) -> TestClient:
    settings = Settings(media_root=tmp_path, thumbs_dir=tmp_path / "thumbs",
                        previews_dir=tmp_path / "previews", web_dist_dir=settings_dist)
    return TestClient(create_server_app(settings, store=InMemoryM0Store(),
                                        broker=InMemoryJobBroker(), web_dist_dir=web_dist_dir))


@pytest.fixture
def spa(tmp_path: Path, dist: Path):
    with _client(tmp_path, dist) as c:
        yield c


def _is_control_page(r) -> bool:
    return (r.status_code == 200 and r.headers["content-type"] == "text/html; charset=utf-8"
            and r.text == INDEX_HTML)


# -- the SPA -------------------------------------------------------------------------

def test_index_serves_built_spa(spa: TestClient) -> None:
    r = spa.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"] == "text/html; charset=utf-8"
    assert r.headers["cache-control"] == "no-cache"
    assert r.text == SPA_HTML


def test_hashed_assets_are_immutable(spa: TestClient) -> None:
    r = spa.get("/assets/index-abc123.js")
    assert r.status_code == 200
    assert r.content == JS
    assert r.headers["cache-control"] == IMMUTABLE_CACHE
    assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert r.headers["content-type"].startswith("text/javascript")
    css = spa.get("/assets/index-def456.css")
    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")


def test_missing_asset_is_404(spa: TestClient) -> None:
    assert spa.get("/assets/index-nope.js").status_code == 404
    assert spa.get("/assets/").status_code == 404           # a directory, not a file


@pytest.mark.parametrize("url", [
    "/assets/../../secret.txt",
    "/assets/%2e%2e/%2e%2e/secret.txt",
    "/assets/..%2f..%2fsecret.txt",
    "/assets/%2e%2e/secret-in-dist.txt",
    "/assets/%2e%2e/index.html",
])
def test_asset_path_traversal_is_404(spa: TestClient, url: str) -> None:
    r = spa.get(url)
    assert r.status_code == 404
    assert b"not for you" not in r.content and b"outside assets/" not in r.content


def test_asset_absolute_path_is_404(spa: TestClient, tmp_path: Path) -> None:
    secret = (tmp_path / "secret.txt").resolve().as_posix()
    assert spa.get(f"/assets/{secret}").status_code == 404


def test_asset_symlink_escaping_root_is_404(tmp_path: Path, dist: Path) -> None:
    link = dist / "assets" / "escape.txt"
    try:
        link.symlink_to(tmp_path / "secret.txt")
    except (OSError, NotImplementedError):
        pytest.skip("no symlink privilege on this machine")
    with _client(tmp_path, dist) as c:
        assert c.get("/assets/escape.txt").status_code == 404


def test_favicons(spa: TestClient) -> None:
    r = spa.get("/favicon.svg")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/svg+xml")
    assert spa.get("/favicon.ico").status_code == 404       # not in this build
    assert spa.get("/favicon.svg?name=../../secret.txt").status_code == 200


def test_control_page_stays_available(spa: TestClient) -> None:
    assert _is_control_page(spa.get("/control"))


def test_settings_web_dist_dir_is_used(tmp_path: Path, dist: Path) -> None:
    with _client(tmp_path, settings_dist=dist) as c:
        assert c.get("/").text == SPA_HTML
        assert c.get("/assets/index-abc123.js").status_code == 200


def test_explicit_web_dist_dir_wins_over_settings(tmp_path: Path, dist: Path) -> None:
    empty = tmp_path / "empty-dist"
    empty.mkdir()
    with _client(tmp_path, web_dist_dir=dist, settings_dist=empty) as c:
        assert c.get("/").text == SPA_HTML


# -- fallback to the M0 control page ---------------------------------------------------

def test_index_without_dist_is_control_page(tmp_path: Path) -> None:
    with _client(tmp_path) as c:
        assert _is_control_page(c.get("/"))
        assert _is_control_page(c.get("/control"))
        r = c.get("/assets/index-abc123.js")
        assert r.status_code == 404
        assert r.json() == {"detail": "web assets not built"}
        assert c.get("/favicon.svg").status_code == 404


def test_index_with_unbuilt_dist_is_control_page(tmp_path: Path) -> None:
    unbuilt = tmp_path / "web" / "dist"
    unbuilt.mkdir(parents=True)                             # no index.html yet
    with _client(tmp_path, unbuilt) as c:
        assert _is_control_page(c.get("/"))
        assert c.get("/assets/index-abc123.js").status_code == 404


# -- the API is untouched ----------------------------------------------------------------

def test_api_routes_unaffected(spa: TestClient) -> None:
    r = spa.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "service": "rawselect-server"}
    missing = spa.get("/api/v1/does-not-exist")
    assert missing.status_code == 404
    assert missing.headers["content-type"] == "application/json"
    assert missing.json() == {"detail": "Not Found"}
    assert spa.get("/api/v1/shoots").json() == []


# -- rawselect serve: finding web/dist ---------------------------------------------------

def test_resolve_web_dist_dir_finds_repo_build(tmp_path: Path, dist: Path) -> None:
    assert cli._resolve_web_dist_dir(NO_ENV, repo_root=tmp_path) == dist


def test_resolve_web_dist_dir_none_when_unbuilt(tmp_path: Path) -> None:
    assert cli._resolve_web_dist_dir(NO_ENV, repo_root=tmp_path) is None
    (tmp_path / "web" / "dist").mkdir(parents=True)       # dist/ without index.html
    assert cli._resolve_web_dist_dir(NO_ENV, repo_root=tmp_path) is None


def test_resolve_web_dist_dir_prefers_settings(tmp_path: Path, dist: Path) -> None:
    configured = tmp_path / "elsewhere"
    assert cli._resolve_web_dist_dir(Settings(web_dist_dir=configured),
                                     repo_root=tmp_path) == configured


def test_repo_root_is_the_checkout() -> None:
    assert (cli._REPO_ROOT / "backend" / "pyproject.toml").is_file()
    assert (cli._REPO_ROOT / "web" / "package.json").is_file()


def test_web_dist_dir_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RAWSELECT_WEB_DIST_DIR", str(tmp_path))
    assert Settings().web_dist_dir == tmp_path
    report = cli.collect_doctor_report(Settings())
    assert report["settings"]["web_dist_dir"] == str(tmp_path)


def test_serve_passes_repo_build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                 dist: Path) -> None:
    seen = {}
    monkeypatch.setattr(cli, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: seen.update(app=app))
    monkeypatch.setattr("rawselect.server.app.create_server_app",
                        lambda settings, web_dist_dir=None: ("server", web_dist_dir))
    monkeypatch.delenv("RAWSELECT_WEB_DIST_DIR", raising=False)
    cli.get_settings.cache_clear()
    try:
        assert cli.main(["serve"]) == 0
    finally:
        cli.get_settings.cache_clear()
    assert seen["app"] == ("server", dist)
