"""Contract tests for /items filtering/search and timezone-aligned visualization."""
from datetime import datetime, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.hyh import app as api, db


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "filter-tz.sqlite3")
    with TestClient(
        api.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
        headers={"Authorization": "Bearer " + "a" * 43},
    ) as client:
        yield client


def test_items_cursor_and_offset_filtering_escape_wildcards_and_bind_cursor(client):
    records = [
        {"url": "https://example.invalid/rust-1", "title": "100% Rust_Guide", "text": "Systems programming",
         "ts": 1790208000000, "source": "plugin", "channel": "edu"},
        {"url": "https://example.invalid/rust-2", "title": "100X RustXGuide", "text": "Unrelated wildcard trap",
         "ts": 1790208001000, "source": "plugin", "channel": "edu"},
        {"url": "https://example.invalid/news-1", "title": "Daily Macro Report", "text": "100% Rust_Guide mention",
         "ts": 1790208002000, "source": "import", "channel": "news"},
        {"url": "https://example.invalid/ent-1", "title": "Cyber Anime Trailer", "text": "100% Rust_Guide review",
         "ts": 1790208003000, "source": "plugin", "channel": "ent"},
    ]
    for record in records:
        assert client.post("/collect", json=record).status_code == 200

    # Literal % and _ in q must be escaped rather than acting as SQL wildcards.
    first = client.get("/items", params={"pagination": "cursor", "page_size": 2, "q": "100% Rust_Guide"})
    assert first.status_code == 200
    first_data = first.json()
    assert first_data["total"] == 3
    assert first_data["has_more"] is True
    assert [row["url"] for row in first_data["items"]] == [
        "https://example.invalid/ent-1",
        "https://example.invalid/news-1",
    ]

    # Changing filters mid-cursor must fail with 400 rather than mixing snapshots.
    mismatch = client.get("/items", params={
        "pagination": "cursor", "page_size": 2, "cursor": first_data["next_cursor"], "q": "Daily",
    })
    assert mismatch.status_code == 400
    assert client.get("/items", params={
        "pagination": "cursor", "page_size": 2, "cursor": first_data["next_cursor"],
    }).status_code == 400

    # Continuing with the exact same filter completes the snapshot cleanly.
    second = client.get("/items", params={
        "pagination": "cursor", "page_size": 2, "cursor": first_data["next_cursor"], "q": "100% Rust_Guide",
    })
    assert second.status_code == 200
    second_data = second.json()
    assert second_data["has_more"] is False
    assert [row["url"] for row in second_data["items"]] == ["https://example.invalid/rust-1"]

    # Combined source + channel + timestamp range filtering works in both pagination modes.
    filtered = client.get("/items", params={
        "pagination": "cursor", "source": "plugin", "channel": "EDU",
        "from_ts": 1790208000500, "to_ts": 1790208002500,
    }).json()
    assert filtered["total"] == 1
    assert filtered["items"][0]["url"] == "https://example.invalid/rust-2"

    legacy = client.get("/items", params={"source": "import", "channel": "news"}).json()
    assert legacy["total"] == 1
    assert legacy["items"][0]["url"] == "https://example.invalid/news-1"

    # Blank or reversed filters return 400.
    assert client.get("/items", params={"q": "   "}).status_code == 400
    assert client.get("/items", params={"channel": "   "}).status_code == 400
    assert client.get("/items", params={"from_ts": 200, "to_ts": 100}).status_code == 400


def test_visualization_timezone_offset_buckets_local_dates_and_isolates_cache(client, monkeypatch):
    # 2026-09-24 20:30 UTC == 2026-09-25 04:30 UTC+08:00
    base_ts = int(datetime(2026, 9, 24, 20, 30, tzinfo=timezone.utc).timestamp() * 1000)
    for idx in range(5):
        assert client.post("/collect", json={
            "url": f"https://example.invalid/tz/{idx}",
            "title": f"TZ Sample {idx}",
            "text": "Timezone test content",
            "ts": base_ts + idx * 60_000,
            "source": "plugin",
        }).status_code == 200

    calls = []

    def fake_pipeline(rows):
        calls.append(len(rows))
        frame = pd.DataFrame({
            "id": [r["id"] for r in rows],
            "ts": [r["ts"] for r in rows],
            "title": [r["title"] for r in rows],
            "sentiment": ["positive"] * len(rows),
            "polarity": [0.8] * len(rows),
            "similarity": [0.0, 0.9, 0.9, 0.2, 0.1],
            "category": ["learning"] * len(rows),
        })
        return {"ok": True, "input_count": len(rows), "df3": frame}

    monkeypatch.setattr(api, "_execute_lsj_pipeline", fake_pipeline)
    window = {"from_ts": base_ts - 3600_000, "to_ts": base_ts + 3600_000}

    utc_res = client.get("/dashboard/visualization", params=window).json()
    assert utc_res["analysis_status"] == "ready"
    assert utc_res["date_timezone"] == "UTC"
    assert utc_res["global"]["time_series"][0]["date"] == "2026-09-24"
    assert utc_res["global"]["hourly_distribution"] == {"20": 5}

    # UTC+8 (+480 minutes) shifts those exact timestamps into 2026-09-25 04:xx and cannot hit UTC cache.
    cst_res = client.get("/dashboard/visualization", params={**window, "tz_offset_minutes": 480}).json()
    assert cst_res["analysis_status"] == "ready"
    assert cst_res["cached"] is False
    assert cst_res["date_timezone"] == "UTC+08:00"
    assert cst_res["global"]["time_series"][0]["date"] == "2026-09-25"
    assert cst_res["global"]["hourly_distribution"] == {"4": 5}
    assert len(calls) == 2

    # Repeating the same timezone window reuses the timezone-specific cache.
    cst_cached = client.get("/dashboard/visualization", params={**window, "tz_offset_minutes": 480}).json()
    assert cst_cached["cached"] is True
    assert cst_cached["date_timezone"] == "UTC+08:00"
    assert len(calls) == 2

    # Out-of-bounds timezone offsets return 422.
    assert client.get("/dashboard/visualization", params={**window, "tz_offset_minutes": 900}).status_code == 422
