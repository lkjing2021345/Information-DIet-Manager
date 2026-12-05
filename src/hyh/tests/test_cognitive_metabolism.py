"""Tests for Cognitive Metabolism Rings, 24h Circadian Spectrum, 256-d PCA Constellation,
Serendipity Resurfacing, and Diet Prescription Modes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.hyh import app as app_mod
from src.hyh import db
from src.hyh.search_engine import remove_search_index


ADMIN_KEY = "A" * 44
COLLECTOR_KEY = "C" * 44


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "metabolism_test.sqlite3"
    monkeypatch.setenv("IDM_DB_PATH", str(db_file))
    monkeypatch.setenv("IDM_ADMIN_TOKEN", ADMIN_KEY)
    monkeypatch.setenv("IDM_COLLECTOR_TOKEN", COLLECTOR_KEY)
    monkeypatch.setattr(db, "DB_PATH", db_file)
    with TestClient(app_mod.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        yield client
    remove_search_index(db_file)


def test_empty_database_preserves_strict_null_ring_truthfulness(isolated_client: TestClient):
    headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    res = isolated_client.get("/dashboard/metabolism?days=7", headers=headers)
    assert res.status_code == 200
    body = res.json()
    assert body["rings"]["deep_signal"]["score"] is None
    assert body["rings"]["focus_calm"]["score"] is None
    assert body["rings"]["perspective_entropy"]["score"] is None
    assert len(body["circadian_hours"]) == 24
    assert all(h["item_count"] == 0 and h["dwell_ms"] == 0 for h in body["circadian_hours"])
    assert body["constellation"]["node_count"] == 0
    assert body["serendipity"] == []


def test_diet_mode_and_collector_pulse_boundary(isolated_client: TestClient):
    admin_headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    collector_headers = {"Authorization": f"Bearer {COLLECTOR_KEY}"}

    # Collector cannot read private metabolism or mutate diet mode
    assert isolated_client.get("/dashboard/metabolism", headers=collector_headers).status_code == 403
    assert isolated_client.post("/diet/mode", json={"mode": "deep_work"}, headers=collector_headers).status_code == 403

    # Admin updates diet mode; collector reads non-private pulse policy
    res = isolated_client.post("/diet/mode", json={"mode": "deep_work"}, headers=admin_headers)
    assert res.status_code == 200
    assert res.json()["mode"] == "deep_work"
    assert "ent" in res.json()["targets"]["restricted_channels"]

    pulse = isolated_client.get("/diet/pulse", headers=collector_headers)
    assert pulse.status_code == 200
    pulse_body = pulse.json()
    assert pulse_body["mode"] == "deep_work"
    assert set(pulse_body.keys()) == {"mode", "updated_at", "targets"}


def test_metabolism_rings_pca_constellation_and_serendipity_end_to_end(isolated_client: TestClient):
    admin_headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    collector_headers = {"Authorization": f"Bearer {COLLECTOR_KEY}"}
    now_ms = 1_760_000_000_000

    # Seed an older deep-read item on SQLite architecture (for Serendipity resurfacing)
    older_ts = now_ms - 5 * 86_400_000
    items = [
        {
            "url": "https://sqlite.org/wal-internals",
            "title": "SQLite WAL B-tree Concurrency Internals",
            "text": "Database indexing, B-tree query planner, write-ahead log isolation and SQLite storage.",
            "ts": older_ts,
            "source": "plugin",
            "channel": "edu",
        },
        {
            "url": "https://arxiv.org/abs/neural-attention",
            "title": "Transformer Neural Attention Scaling Laws",
            "text": "Deep learning transformer quantization, ONNX inference, tensor embedding space.",
            "ts": now_ms - 7_200_000,
            "source": "plugin",
            "channel": "edu",
        },
        {
            "url": "https://economist.example/macro-policy",
            "title": "Global Central Bank Monetary Interest Rates",
            "text": "Inflation bond yield curves, fiscal liquidity and macroeconomic trade balances.",
            "ts": now_ms - 5_400_000,
            "source": "plugin",
            "channel": "news",
        },
        {
            "url": "https://video.example/short-meme",
            "title": "Viral Funny Cat Compilation Clip",
            "text": "Hilarious meme trends celebrity gossip entertainment video stream.",
            "ts": now_ms - 3_600_000,
            "source": "plugin",
            "channel": "ent",
        },
        {
            "url": "https://db-notes.example/postgres-vs-sqlite",
            "title": "数据库索引优化与事务隔离查询计划",
            "text": "深入剖析数据库索引 B-tree 与慢查询优化、WAL 并发读写性能调优。",
            "ts": now_ms - 1_200_000,
            "source": "plugin",
            "channel": "edu",
        },
    ]
    for item in items:
        r = isolated_client.post("/collect", json=item, headers=collector_headers)
        assert r.status_code == 200

    # Record visits: 2 deep reads + 1 shallow switch
    visits = [
        {"url": "https://sqlite.org/wal-internals", "visited_at": older_ts + 1000, "active_dwell_ms": 240_000, "max_scroll_pct": 92},
        {"url": "https://db-notes.example/postgres-vs-sqlite", "visited_at": now_ms - 1_100_000, "active_dwell_ms": 180_000, "max_scroll_pct": 85},
        {"url": "https://video.example/short-meme", "visited_at": now_ms - 3_500_000, "active_dwell_ms": 8_000, "max_scroll_pct": 15},
    ]
    for v in visits:
        vr = isolated_client.post("/collect/visit", json=v, headers=collector_headers)
        assert vr.status_code == 200

    from src.hyh.cognitive_metabolism import compute_cognitive_metabolism
    with db.get_conn() as conn:
        snap = compute_cognitive_metabolism(conn, db.DB_PATH, days=7, now_ms=now_ms)

    # Measured attention rings: 420s deep out of 428s total (~98.1%), 1 shallow out of 3 visits (focus_calm = 66.7%)
    assert snap["rings"]["deep_signal"]["score"] > 95.0
    assert snap["rings"]["focus_calm"]["score"] == pytest.approx(66.7, abs=0.2)
    assert snap["rings"]["perspective_entropy"]["score"] is not None
    assert snap["rings"]["perspective_entropy"]["score"] > 40.0

    # 256-d PCA Constellation has 5 nodes in [-1, 1] and links the bilingual DB articles!
    const = snap["constellation"]
    assert const["dim"] == 256
    assert const["node_count"] == 5
    for node in const["nodes"]:
        assert -1.0 <= node["x"] <= 1.0
        assert -1.0 <= node["y"] <= 1.0
        assert node["category"] in {
            "learning",
            "news",
            "tools",
            "social",
            "entertainment",
            "shopping",
            "other",
        }
    node_cats = {node["url"]: node["category"] for node in const["nodes"]}
    assert node_cats["https://arxiv.org/abs/neural-attention"] == "learning"
    assert node_cats["https://economist.example/macro-policy"] == "news"
    assert node_cats["https://video.example/short-meme"] == "entertainment"
    assert const["edge_count"] >= 1

    # Serendipity Resurfacing: recent Chinese DB article (index 4) awakens older English SQLite WAL article (index 0)
    # Wait: recent_focus takes latest min(5, 5) when <=5 items; let's add 4 more recent items so older_ts is outside top-5!
    for extra in range(4):
        isolated_client.post(
            "/collect",
            json={
                "url": f"https://recent.example/note-{extra}",
                "title": f"Recent Systems Note {extra}",
                "text": "SQLite B-tree database query optimization and WAL concurrency.",
                "ts": now_ms - (500_000 - extra * 50_000),
                "source": "plugin",
                "channel": "edu",
            },
            headers=collector_headers,
        )

    with db.get_conn() as conn:
        snap2 = compute_cognitive_metabolism(conn, db.DB_PATH, days=7, now_ms=now_ms)
    assert len(snap2["serendipity"]) >= 1
    gem_urls = [g["url"] for g in snap2["serendipity"]]
    assert "https://sqlite.org/wal-internals" in gem_urls
