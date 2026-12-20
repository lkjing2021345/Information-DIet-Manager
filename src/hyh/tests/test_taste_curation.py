"""Contract, cursor-stability, Priority-0 classification, and Dual-Ledger Feed Snacking tests."""
from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from src.hyh import db
from src.hyh.app import app
from src.hyh.taste_curation import curation_sidecar_path


ADMIN_KEY = "a" * 44
COLLECTOR_KEY = "c" * 44


def _admin_headers(confirm: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    if confirm:
        headers["X-IDM-Confirm"] = confirm
    return headers


def _collector_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {COLLECTOR_KEY}"}


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "curation_test.sqlite3"
    monkeypatch.setenv("IDM_DB_PATH", str(db_file))
    monkeypatch.setenv("IDM_ADMIN_TOKEN", ADMIN_KEY)
    monkeypatch.setenv("IDM_COLLECTOR_TOKEN", COLLECTOR_KEY)
    monkeypatch.setattr(db, "DB_PATH", db_file)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        yield client, db_file


def _seed_articles(client: TestClient, now_ms: int) -> list[int]:
    batch = {
        "items": [
            {
                "url": f"https://www.bilibili.com/video/BV1test00{i}",
                "title": f"视频与视觉文化长谈 #{i}",
                "text": "探讨电影摄影机调度、剪辑节奏与声画对位叙事结构。" * 6,
                "ts": now_ms - i * 3_600_000,
                "source": "plugin",
                "channel": "ent",
            }
            for i in range(1, 7)
        ]
    }
    res = client.post("/collect/batch", json=batch, headers=_collector_headers())
    assert res.status_code == 200
    assert res.json()["inserted"] == 6
    listed = client.get("/items?page_size=20", headers=_admin_headers()).json()["items"]
    return [int(row["id"]) for row in listed]


def test_curation_auth_confirm_and_cursor_pagination_stability(isolated_client):
    client, db_file = isolated_client
    now_ms = int(time.time() * 1000)
    item_ids = _seed_articles(client, now_ms)
    target_id = item_ids[0]

    # Collector role cannot mutate curation
    forbidden = client.post(
        "/curation/item",
        json={"item_id": target_id, "starred": True},
        headers={**_collector_headers(), "X-IDM-Confirm": "update-curation"},
    )
    assert forbidden.status_code == 403

    # Missing X-IDM-Confirm header rejected
    missing_confirm = client.post(
        "/curation/item",
        json={"item_id": target_id, "starred": True},
        headers=_admin_headers(),
    )
    assert missing_confirm.status_code == 400

    # Open a keyset cursor page BEFORE curating
    page1 = client.get(
        "/items?pagination=cursor&page_size=2&include_curation=true",
        headers=_admin_headers(),
    )
    assert page1.status_code == 200
    next_cursor = page1.json()["next_cursor"]
    assert next_cursor

    # Mutate star, digestion_override, custom_category, and custom_tags
    curate_res = client.post(
        "/curation/item",
        json={
            "item_id": target_id,
            "starred": True,
            "digestion_override": "deep",
            "custom_category": "Learning",
            "custom_tags": ["#电影剪辑", "蒙太奇", "电影剪辑"],
        },
        headers=_admin_headers("update-curation"),
    )
    assert curate_res.status_code == 200
    curated = curate_res.json()["curation"]
    assert curated["starred"] is True
    assert curated["digestion_override"] == "deep"
    assert curated["custom_category"] == "Learning"
    assert curated["custom_tags"] == ["电影剪辑", "蒙太奇"]
    assert curation_sidecar_path(db_file).exists()

    # Keyset cursor opened prior to curation MUST remain valid (no 409 snapshot_expired)
    page2 = client.get(
        f"/items?pagination=cursor&page_size=2&cursor={next_cursor}&include_curation=true",
        headers=_admin_headers(),
    )
    assert page2.status_code == 200
    assert len(page2.json()["items"]) == 2

    # Reloading page 1 surfaces enriched curation metadata
    refreshed = client.get(
        "/items?pagination=cursor&page_size=2&include_curation=true",
        headers=_admin_headers(),
    ).json()["items"]
    first = next(it for it in refreshed if int(it["id"]) == target_id)
    assert first["curation"]["starred"] is True
    assert first["curation"]["custom_category"] == "Learning"

    # Search also enriches curation when requested
    searched = client.get(
        "/items/search?q=声画对位&mode=hybrid&include_curation=true",
        headers=_admin_headers(),
    )
    assert searched.status_code == 200
    found = next(it for it in searched.json()["items"] if int(it["id"]) == target_id)
    assert found["curation"]["starred"] is True


def test_priority_zero_category_override_and_gold_training_export(isolated_client):
    client, db_file = isolated_client
    now_ms = int(time.time() * 1000)
    item_ids = _seed_articles(client, now_ms)

    # Initial visualization classifies bilibili.com ent items as Entertainment
    vis_before = client.get("/dashboard/visualization?days=7", headers=_admin_headers())
    assert vis_before.status_code == 200
    counts_before = vis_before.json()["category_counts"]
    assert int(counts_before.get("entertainment", 0)) == 6
    assert int(counts_before.get("learning", 0)) == 0

    # Curate two items to Learning and one to Tools
    for iid in item_ids[:2]:
        r = client.post(
            "/curation/item",
            json={"item_id": iid, "custom_category": "Learning"},
            headers=_admin_headers("update-curation"),
        )
        assert r.status_code == 200
    r3 = client.post(
        "/curation/item",
        json={"item_id": item_ids[2], "custom_category": "Tools"},
        headers=_admin_headers("update-curation"),
    )
    assert r3.status_code == 200

    # Visualization automatically busts stale cache via curation_sig without force=true!
    vis_after = client.get("/dashboard/visualization?days=7", headers=_admin_headers())
    assert vis_after.status_code == 200
    assert vis_after.json()["cached"] is False
    counts_after = vis_after.json()["category_counts"]
    assert int(counts_after.get("learning", 0)) == 2
    assert int(counts_after.get("tools", 0)) == 1
    assert int(counts_after.get("entertainment", 0)) == 3

    # Gold-standard curated training export returns only the 3 human-labeled rows
    export_res = client.get(
        "/export/lsj/training?label_field=curated&fmt=json&dedup_by_input=false",
        headers=_admin_headers(),
    )
    assert export_res.status_code == 200
    exported = export_res.json()
    assert len(exported) == 3
    assert sorted(row["label"] for row in exported) == ["Learning", "Learning", "Tools"]

    # Deleting a single item evicts its curation row; wiping all data removes sidecar
    del_one = client.delete(
        f"/items/{item_ids[0]}",
        headers=_admin_headers("delete-record"),
    )
    assert del_one.status_code == 200
    export_after_del = client.get(
        "/export/lsj/training?label_field=curated&fmt=json&dedup_by_input=false",
        headers=_admin_headers(),
    ).json()
    assert len(export_after_del) == 2

    wipe = client.delete("/data", headers=_admin_headers("delete-all"))
    assert wipe.status_code == 200
    assert not curation_sidecar_path(db_file).exists()


def test_dual_ledger_feed_snacking_and_window_delta(isolated_client):
    client, _ = isolated_client
    now_ms = int(time.time() * 1000)
    prev_window_ts = now_ms - 9 * 86_400_000  # 9 days ago (inside previous 7d baseline window)
    curr_window_ts = now_ms - 2 * 3_600_000   # 2 hours ago (inside current 7d window)

    # Seed 1 baseline article + 1 current article
    ingest = client.post(
        "/collect/batch",
        json={
            "items": [
                {
                    "url": "https://aeon.co/essays/baseline-essay",
                    "title": "Previous Week Deep Essay",
                    "text": "A long reflective essay read last week." * 8,
                    "ts": prev_window_ts,
                    "source": "plugin",
                    "channel": "edu",
                },
                {
                    "url": "https://aeon.co/essays/current-essay",
                    "title": "Current Week Deep Essay",
                    "text": "A deeply read longform essay this week." * 8,
                    "ts": curr_window_ts,
                    "source": "plugin",
                    "channel": "edu",
                },
            ]
        },
        headers=_collector_headers(),
    )
    assert ingest.status_code == 200

    # Record baseline visit (3 min deep) + heavy baseline feed snacking (7 min) -> ~30% deep
    assert client.post(
        "/collect/visit",
        json={
            "url": "https://aeon.co/essays/baseline-essay",
            "visited_at": prev_window_ts,
            "active_dwell_ms": 180_000,
            "max_scroll_pct": 85,
        },
        headers=_collector_headers(),
    ).status_code == 200
    assert client.post(
        "/collect/feed",
        json={
            "url": "https://www.weibo.com/u/99999?tab=feed#stream",
            "channel": "soc",
            "started_at": prev_window_ts + 60_000,
            "active_dwell_ms": 420_000,
            "scroll_bursts": 22,
        },
        headers=_collector_headers(),
    ).status_code == 200

    # Record current visit (6 min deep) + light feed snacking (2 min, idempotent upsert) -> 75% deep!
    assert client.post(
        "/collect/visit",
        json={
            "url": "https://aeon.co/essays/current-essay",
            "visited_at": curr_window_ts,
            "active_dwell_ms": 360_000,
            "max_scroll_pct": 92,
        },
        headers=_collector_headers(),
    ).status_code == 200
    feed_ack_1 = client.post(
        "/collect/feed",
        json={
            "url": "https://www.weibo.com/?topnav=1&wvr=6# secret",
            "channel": "soc",
            "started_at": curr_window_ts + 120_000,
            "active_dwell_ms": 60_000,
            "scroll_bursts": 5,
        },
        headers=_collector_headers(),
    )
    assert feed_ack_1.status_code == 200
    assert feed_ack_1.json() == {"recorded": 1, "host": "weibo.com"}

    # Heartbeat update for same started_at takes MAX(dwell, bursts)
    feed_ack_2 = client.post(
        "/collect/feed",
        json={
            "url": "https://weibo.com/hot",
            "channel": "soc",
            "started_at": curr_window_ts + 120_000,
            "active_dwell_ms": 120_000,
            "scroll_bursts": 11,
        },
        headers=_collector_headers(),
    )
    assert feed_ack_2.status_code == 200

    # Private/localhost feed URLs must be rejected
    bad_feed = client.post(
        "/collect/feed",
        json={
            "url": "http://127.0.0.1:8080/feed",
            "channel": "soc",
            "started_at": curr_window_ts,
            "active_dwell_ms": 15_000,
            "scroll_bursts": 2,
        },
        headers=_collector_headers(),
    )
    assert bad_feed.status_code == 400

    # Verify reading archive was NEVER polluted by weibo feed URLs
    items_payload = client.get("/items?page_size=20", headers=_admin_headers()).json()
    assert items_payload["total"] == 2
    assert all("weibo.com" not in row["url"] for row in items_payload["items"])

    # Verify metabolism snapshot folds feed_snacking AND computes positive window_delta
    metab = client.get("/dashboard/metabolism?days=7", headers=_admin_headers()).json()
    assert metab["feed_snacking"]["total_dwell_ms"] == 120_000
    assert metab["feed_snacking"]["session_count"] == 1
    assert metab["feed_snacking"]["scroll_bursts"] == 11
    assert metab["feed_snacking"]["top_hosts"][0]["host"] == "weibo.com"

    assert metab["rings"]["deep_signal"]["score"] == 75.0
    assert metab["rings"]["deep_signal"]["feed_dwell_ms"] == 120_000
    assert metab["window_delta"]["has_baseline"] is True
    assert metab["window_delta"]["deep_pct_delta"] == 45.0  # 75.0% vs 30.0%
    assert metab["window_delta"]["feed_dwell_delta_ms"] == -300_000  # 2m vs 7m
