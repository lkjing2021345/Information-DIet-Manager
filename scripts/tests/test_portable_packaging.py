"""Tests for Windows zero-friction portable bundle assembly & hygiene gate."""
from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from scripts.build_portable_windows import (
    assemble_portable_layout,
    audit_portable_staging_tree,
    configure_embedded_pth,
    create_portable_zip,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_dist(root: Path) -> Path:
    dist = root / "synth_frontend_dist"
    (dist / "assets").mkdir(parents=True, exist_ok=True)
    (dist / "index.html").write_text(
        '<!doctype html><html><head><title>IDM</title></head><body><div id="app"></div></body></html>',
        encoding="utf-8",
    )
    (dist / "assets" / "index.js").write_text("console.log('idm');\n", encoding="utf-8")
    (dist / "assets" / "index.css").write_text("body{margin:0}\n", encoding="utf-8")
    return dist


def test_portable_layout_bundles_clean_app_and_strips_dev_tests_and_secrets(tmp_path: Path):
    synth_dist = _make_synthetic_dist(tmp_path)
    staging = tmp_path / "staging"
    assemble_portable_layout(
        PROJECT_ROOT,
        staging,
        auto_build_frontend=False,
        dist_override=synth_dist,
    )

    # Required user-facing runtime assets exist
    assert (staging / "Start-IDM-Desktop.bat").is_file()
    assert (staging / "快速上手指南.txt").is_file()
    assert (staging / "assets" / "idm-app.ico").is_file()
    assert (staging / "assets" / "idm-app.ico").read_bytes()[:4] == b"\x00\x00\x01\x00"
    assert (staging / "frontend" / "dist" / "index.html").is_file()
    assert (staging / "frontend" / "dist" / "assets" / "index.js").is_file()
    assert (staging / "chrome-extension" / "manifest.json").is_file()
    assert (staging / "chrome-extension" / "collector-core.js").is_file()
    assert (staging / "chrome-extension" / "popup.html").is_file()
    assert (staging / "chrome-extension" / "icons" / "icon-16.png").is_file()
    assert (staging / "chrome-extension" / "icons" / "icon-128.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (staging / "scripts" / "run_desktop.py").is_file()
    assert (staging / "scripts" / "windows_bootstrap.ps1").is_file()
    assert (staging / "src" / "hyh" / "llm_nutrition.py").is_file()
    assert (staging / "src" / "hyh" / "taste_curation.py").is_file()

    # Dev-only directories and test suites are strictly excluded
    assert not (staging / "chrome-extension" / "node_modules").exists()
    assert not (staging / "chrome-extension" / "tests").exists()
    assert not (staging / "chrome-extension" / "package.json").exists()
    assert not (staging / "src" / "hyh" / "tests").exists()
    assert not (staging / "src" / "lsj" / "tests").exists()
    assert audit_portable_staging_tree(staging) == []

    # Injecting a personal database or credential file is caught by hygiene gate
    rogue_db = staging / "personal.sqlite3"
    rogue_db.write_bytes(b"sqlite")
    violations = audit_portable_staging_tree(staging)
    assert any("personal.sqlite3" in v for v in violations)
    with pytest.raises(RuntimeError):
        create_portable_zip(staging, tmp_path / "bad.zip")

    rogue_db.unlink()
    zip_out = tmp_path / "InformationDietManager-Portable.zip"
    digest = create_portable_zip(staging, zip_out)
    assert len(digest) == 64
    assert zip_out.is_file()
    assert Path(str(zip_out) + ".sha256").is_file()
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
        assert "InformationDietManager/Start-IDM-Desktop.bat" in names
        assert "InformationDietManager/chrome-extension/manifest.json" in names
        assert "InformationDietManager/frontend/dist/index.html" in names


def test_configure_embedded_pth_enables_site_packages_and_bundle_root(tmp_path: Path):
    embed_dir = tmp_path / "runtime" / "python"
    embed_dir.mkdir(parents=True)
    (embed_dir / "python312.zip").write_bytes(b"PK")
    (embed_dir / "python312._pth").write_text("python312.zip\n.\n#import site\n", encoding="utf-8")

    pth = configure_embedded_pth(embed_dir)
    lines = pth.read_text(encoding="utf-8").splitlines()
    assert "python312.zip" in lines
    assert "Lib/site-packages" in lines
    assert "../.." in lines
    assert "import site" in lines
