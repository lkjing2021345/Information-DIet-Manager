from __future__ import annotations

from pathlib import Path
import sqlite3
import pytest

from scripts.seed_demo_showcase import default_demo_db_path, seed_isolated_demo_database
from src.hyh.cognitive_metabolism import compute_cognitive_metabolism
from src.hyh.db import _default_db_path
from src.hyh.llm_nutrition import close_nutrition_sidecar, enrich_items_with_nutrition
from src.hyh.static_ui import serve_ui_asset
from src.hyh.taste_curation import close_curation_sidecar, enrich_items_with_curation


def test_demo_sandbox_safety_guards_refuse_personal_or_non_demo_paths() -> None:
    with pytest.raises(RuntimeError, match="personal default database"):
        seed_isolated_demo_database(_default_db_path())

    repo_root = Path(__file__).resolve().parents[2]
    unsafe_outside_temp = repo_root / "personal_vault.sqlite3"
    with pytest.raises(RuntimeError, match="OS temp directory or include 'demo'"):
        seed_isolated_demo_database(unsafe_outside_temp)

    demo_default = default_demo_db_path()
    assert demo_default != _default_db_path().resolve()
    assert "demo" in demo_default.name.lower()


def test_seed_isolated_demo_database_populates_rich_archive_and_nutrition_cards(tmp_path: Path) -> None:
    demo_db = tmp_path / "idm_demo_test.sqlite3"
    result = seed_isolated_demo_database(demo_db, now_ms=1_770_000_000_000, force_reset=True)

    assert result["inserted"] == 26
    assert result["duplicates"] == 0
    assert result["seeded_nutrition"] == 5
    assert result["seeded_curations"] == 3
    assert result["seeded_feeds"] == 3
    assert demo_db.is_file()

    with sqlite3.connect(demo_db) as conn:
        conn.row_factory = sqlite3.Row
        item_ids = [int(r[0]) for r in conn.execute("SELECT id FROM items ORDER BY id").fetchall()]
        visit_count = int(conn.execute("SELECT COUNT(*) FROM page_visits").fetchone()[0])
        media_deep_visits = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM page_visits pv
                JOIN items i ON i.id = pv.item_id
                WHERE (i.url LIKE '%bilibili.com/video/%' OR i.url LIKE '%youtube.com/watch%' OR i.url LIKE '%xiaoyuzhoufm.com/episode/%')
                  AND pv.active_dwell_ms >= 120000
                """
            ).fetchone()[0]
        )
        metabolism = compute_cognitive_metabolism(conn, demo_db, days=7, now_ms=1_770_000_000_000)

    assert len(item_ids) == 26
    assert visit_count == 30
    assert media_deep_visits == 4
    assert metabolism["window_delta"]["has_baseline"] is True
    assert metabolism["window_delta"]["deep_pct_delta"] > 0
    assert metabolism["window_delta"]["focus_calm_delta"] > 0
    assert metabolism["feed_snacking"]["session_count"] == 3

    curation_map = enrich_items_with_curation(demo_db, item_ids)
    close_curation_sidecar(demo_db)
    assert sum(1 for c in curation_map.values() if c["starred"]) == 3

    nutrition_map = enrich_items_with_nutrition(demo_db, item_ids)
    close_nutrition_sidecar(demo_db)
    assert len(nutrition_map) == 5
    qualities = {entry["diet_quality"] for entry in nutrition_map.values()}
    assert "whole_food" in qualities
    assert "high_sodium" in qualities


def test_static_ui_injects_demo_sandbox_marker_only_when_demo_mode_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synth_dist = tmp_path / "dist"
    synth_dist.mkdir(parents=True, exist_ok=True)
    (synth_dist / "index.html").write_text(
        "<!DOCTYPE html><html><head><title>IDM</title></head><body><div id='app'></div></body></html>",
        encoding="utf-8",
    )

    monkeypatch.setenv("IDM_SERVE_FRONTEND", "1")
    monkeypatch.setenv("IDM_FRONTEND_DIST", str(synth_dist))
    monkeypatch.delenv("IDM_DEMO_MODE", raising=False)

    normal_res = serve_ui_asset("/")
    assert normal_res is not None
    normal_html = normal_res.body.decode("utf-8")
    assert 'name="idm-same-origin-api"' in normal_html
    assert 'name="idm-demo-sandbox"' not in normal_html

    monkeypatch.setenv("IDM_DEMO_MODE", "1")
    demo_res = serve_ui_asset("/")
    assert demo_res is not None
    demo_html = demo_res.body.decode("utf-8")
    assert 'name="idm-same-origin-api"' in demo_html
    assert 'name="idm-demo-sandbox"' in demo_html
