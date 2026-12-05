"""Regression tests for P1 architecture, performance, and lifecycle convergence."""
from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess

from fastapi.testclient import TestClient
import pytest

from src.hyh import app as api, data_management as management, db, export_io

ADMIN = {"Authorization": "Bearer " + "a" * 43}
COLLECTOR = {"Authorization": "Bearer " + "c" * 43}
BASE_TS = 1790208000000


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "p1-convergence.sqlite3")
    with TestClient(
        api.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 51400),
        raise_server_exceptions=False,
    ) as http:
        yield http


def make_item(index: int, **overrides):
    payload = {
        "url": f"https://example.com/p1/{index}",
        "title": f"Synthetic P1 {index}",
        "text": f"Synthetic body content for record {index}",
        "ts": BASE_TS + index * 3600_000,
        "source": "plugin",
        "channel": "edu",
    }
    payload.update(overrides)
    return payload


def test_collect_batch_supports_collector_and_admin_with_atomic_dedup(client):
    unauth = client.post("/collect/batch", json={"items": [make_item(0)]})
    assert unauth.status_code == 401

    empty = client.post("/collect/batch", headers=COLLECTOR, json={"items": []})
    assert empty.status_code == 422

    extra_key = client.post(
        "/collect/batch",
        headers=COLLECTOR,
        json={"items": [make_item(0)], "unexpected": True},
    )
    assert extra_key.status_code == 422

    too_many = client.post(
        "/collect/batch",
        headers=COLLECTOR,
        json={"items": [make_item(i) for i in range(51)]},
    )
    assert too_many.status_code == 422

    batch = [
        make_item(1, url="https://github.com/org/repo?token=secret#readme"),
        make_item(2, url="https://github.com/org/repo#section-2"),
        make_item(3, url="https://bilibili.com/video/BV1synthetic", channel="ent"),
    ]
    res = client.post("/collect/batch", headers=COLLECTOR, json={"items": batch})
    assert res.status_code == 200
    assert res.json() == {"inserted": 2, "duplicates": 1, "failed": 0}

    admin_res = client.post(
        "/collect/batch",
        headers=ADMIN,
        json={"items": [make_item(3, url="https://bilibili.com/video/BV1synthetic"), make_item(4)]},
    )
    assert admin_res.status_code == 200
    assert admin_res.json() == {"inserted": 1, "duplicates": 1, "failed": 0}

    items_page = client.get("/items", headers=ADMIN).json()
    assert items_page["total"] == 3
    assert all("secret" not in row["url"] for row in items_page["items"])
    with db.get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 3


def test_windowed_backup_bypasses_full_library_cap_and_merge_restore_preserves_existing(
    client, monkeypatch
):
    batch = [make_item(i, ts=BASE_TS + i * 86_400_000) for i in range(6)]
    assert client.post("/collect/batch", headers=COLLECTOR, json={"items": batch}).status_code == 200

    reversed_window = client.get(
        "/data/backup",
        headers=ADMIN,
        params={"from_ts": BASE_TS + 5000, "to_ts": BASE_TS + 1000},
    )
    assert reversed_window.status_code == 400

    # Simulate a library exceeding MAX_BACKUP_RECORDS overall while fitting per window.
    monkeypatch.setattr(management, "MAX_BACKUP_RECORDS", 3)
    assert client.get("/data/backup", headers=ADMIN).status_code == 413

    win1 = client.get(
        "/data/backup",
        headers=ADMIN,
        params={"from_ts": BASE_TS, "to_ts": BASE_TS + 2 * 86_400_000},
    )
    win2 = client.get(
        "/data/backup",
        headers=ADMIN,
        params={"from_ts": BASE_TS + 3 * 86_400_000, "to_ts": BASE_TS + 5 * 86_400_000},
    )
    assert win1.status_code == 200 and len(win1.json()["items"]) == 3
    assert win2.status_code == 200 and len(win2.json()["items"]) == 3

    assert client.delete("/data", headers={**ADMIN, "X-IDM-Confirm": "delete-all"}).status_code == 200
    assert client.post(
        "/data/restore",
        headers={**ADMIN, "X-IDM-Confirm": "replace-records"},
        json=win1.json(),
    ).status_code == 200
    assert client.post("/analyze/run", headers=ADMIN).status_code == 200

    # Wrong confirmation header for merge mode must be rejected with 400.
    wrong_confirm = client.post(
        "/data/restore?mode=merge",
        headers={**ADMIN, "X-IDM-Confirm": "replace-records"},
        json=win2.json(),
    )
    assert wrong_confirm.status_code == 400

    merged = client.post(
        "/data/restore?mode=merge",
        headers={**ADMIN, "X-IDM-Confirm": "merge-records"},
        json=win2.json(),
    )
    assert merged.status_code == 200
    assert merged.json() == {
        "restored": 3,
        "duplicates": 0,
        "mode": "merge",
        "analysis_cleared": True,
    }
    assert client.get("/items", headers=ADMIN).json()["total"] == 6

    # Re-merging an already present archive skips duplicates and preserves derived stats.
    assert client.post("/analyze/run", headers=ADMIN).status_code == 200
    idempotent = client.post(
        "/data/restore?mode=merge",
        headers={**ADMIN, "X-IDM-Confirm": "merge-records"},
        json=win2.json(),
    )
    assert idempotent.status_code == 200
    assert idempotent.json() == {
        "restored": 0,
        "duplicates": 3,
        "mode": "merge",
        "analysis_cleared": False,
    }
    with db.get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM stats_daily").fetchone()[0] >= 1

    # Duplicate normalized URLs inside a single backup payload are still rejected with 422.
    bad = win1.json()
    bad["items"][1]["url"] = bad["items"][0]["url"] + "#frag"
    bad["sha256"] = hashlib.sha256(management.canonical_items(bad["items"])).hexdigest()
    rejected = client.post(
        "/data/restore?mode=merge",
        headers={**ADMIN, "X-IDM-Confirm": "merge-records"},
        json=bad,
    )
    assert rejected.status_code == 422


def test_backup_coalesces_busy_timeout_pragmas(client, monkeypatch):
    batch = [make_item(i) for i in range(40)]
    assert client.post("/collect/batch", headers=COLLECTOR, json={"items": batch}).status_code == 200

    busy_pragmas = []
    original_get_conn = management.get_conn

    from contextlib import contextmanager

    @contextmanager
    def traced_conn(*args, **kwargs):
        with original_get_conn(*args, **kwargs) as conn:
            conn.set_trace_callback(
                lambda sql: busy_pragmas.append(sql)
                if "PRAGMA busy_timeout" in sql
                else None
            )
            yield conn

    monkeypatch.setattr(management, "get_conn", traced_conn)
    res = client.get("/data/backup", headers=ADMIN)
    assert res.status_code == 200 and len(res.json()["items"]) == 40
    assert 1 <= len(busy_pragmas) <= 2


def test_private_export_staging_dir_reused_without_per_export_powershell(client, monkeypatch):
    assert client.post("/collect", headers=COLLECTOR, json=make_item(0)).status_code == 200
    export_io._cleanup_private_export_dir()
    protect_calls = []
    real_protect = export_io.protect_private_directory

    def counted_protect(path: Path):
        protect_calls.append(path)
        return real_protect(path)

    monkeypatch.setattr(export_io, "protect_private_directory", counted_protect)
    try:
        for _ in range(3):
            assert client.get("/export/lsj?fmt=csv", headers=ADMIN).status_code == 200
            assert client.get("/export/lsj/training?fmt=jsonl", headers=ADMIN).status_code == 200
        if os.name == "nt":
            assert len(protect_calls) == 1
            stage_dir = protect_calls[0]
            assert stage_dir.is_dir()
            script = """
$ErrorActionPreference = 'Stop'
$acl = [System.IO.Directory]::GetAccessControl($env:IDM_STAGE_DIR)
$sid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$rules = $acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier])
if (!$acl.AreAccessRulesProtected -or $rules.Count -ne 2) { exit 1 }
foreach ($rule in $rules) {
    if ($rule.IsInherited -or $rule.AccessControlType -ne 'Allow' -or $rule.IdentityReference.Value -notin @($sid, 'S-1-5-18')) { exit 2 }
}
"""
            powershell = os.path.join(
                os.environ["SystemRoot"], "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
            )
            check = subprocess.run(
                [
                    powershell,
                    "-NoProfile",
                    "-NonInteractive",
                    "-EncodedCommand",
                    base64.b64encode(script.encode("utf-16-le")).decode("ascii"),
                ],
                env={**os.environ, "IDM_STAGE_DIR": str(stage_dir)},
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=15,
            )
            assert check.returncode == 0
    finally:
        export_io._cleanup_private_export_dir()


def test_sqlite_memory_temp_store_and_opt_in_wal_mode(tmp_path, monkeypatch):
    db_file = tmp_path / "wal-optin.sqlite3"
    monkeypatch.setattr(db, "DB_PATH", db_file)
    monkeypatch.setenv("IDM_SQLITE_WAL", "1")
    schema = Path(db.__file__).with_name("schema.sql")
    db.init_db(schema)
    with db.get_conn() as conn:
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        temp_store = conn.execute("PRAGMA temp_store").fetchone()[0]
        synchronous = conn.execute("PRAGMA synchronous").fetchone()[0]
    assert str(journal).lower() == "wal"
    assert temp_store == 2  # MEMORY
    assert synchronous == 1  # NORMAL
