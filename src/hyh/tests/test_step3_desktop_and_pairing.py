"""Security & integration tests for Step 2 word-boundary refinements & Step 3 Desktop / PKCE Pairing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from src.hyh import app as api, db
from src.hyh.local_inference import compute_concept_embedding
from src.hyh.pairing import GLOBAL_PAIRING, PairingCoordinator
from src.hyh.search_engine import remove_search_index

ADMIN_TOKEN = "a" * 43
COLLECTOR_TOKEN = "c" * 43
UI_ORIGIN = "http://127.0.0.1:5173"
EXT_ORIGIN = "chrome-extension://" + ("b" * 32)


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "step3-verify.sqlite3"
    monkeypatch.setattr(db, "DB_PATH", db_file)
    monkeypatch.setenv("IDM_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("IDM_COLLECTOR_TOKEN", COLLECTOR_TOKEN)
    fresh_coord = PairingCoordinator()
    monkeypatch.setattr(api, "GLOBAL_PAIRING", fresh_coord)
    with TestClient(api.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as c:
        c._pairing_coord = fresh_coord  # type: ignore[attr-defined]
        yield c
    remove_search_index(db_file)


def test_step2_short_ascii_concept_keywords_enforce_word_boundaries():
    # "build", "guide", "linux", "storage", "wallet" must NOT trigger ui/ux/rag/wal concepts (dims 0, 5, 26)
    noise_vec = compute_concept_embedding("build quick guide on linux file storage and wallet")
    assert noise_vec[0] == 0.0   # "rag" not matched inside "storage"
    assert noise_vec[5] == 0.0   # "wal" not matched inside "wallet"
    assert noise_vec[26] == 0.0  # "ui"/"ux" not matched inside "build"/"guide"/"linux"

    # Real standalone terms DO trigger their exact concept dimensions
    real_vec = compute_concept_embedding("modern UI and UX design for RAG and SQLite WAL")
    assert real_vec[0] > 0.0
    assert real_vec[5] > 0.0
    assert real_vec[26] > 0.0


def test_pkce_extension_pairing_security_and_scoped_token_delivery(client):
    verifier = secrets.token_urlsafe(32)
    challenge = hashlib.sha256(verifier.encode("utf-8")).hexdigest()

    # Missing or foreign Origin is rejected
    assert client.post(
        "/pair/request",
        json={"client_name": "Evil", "code_challenge": challenge},
    ).status_code == 403
    assert client.post(
        "/pair/request",
        headers={"Origin": "https://evil.example"},
        json={"client_name": "Evil", "code_challenge": challenge},
    ).status_code == 403

    # Valid extension origin creates pending ticket
    req_res = client.post(
        "/pair/request",
        headers={"Origin": EXT_ORIGIN},
        json={"client_name": "IDM Chrome Extension", "code_challenge": challenge},
    )
    assert req_res.status_code == 200
    ticket = req_res.json()
    req_id = ticket["request_id"]
    assert len(ticket["verification_code"]) == 7

    # Pending before approval
    claim_pending = client.post(
        "/pair/claim",
        headers={"Origin": EXT_ORIGIN},
        json={"request_id": req_id, "code_verifier": verifier},
    )
    assert claim_pending.status_code == 200
    assert claim_pending.json()["status"] == "pending"

    # Collector role CANNOT list or approve pairings (admin required!)
    assert client.get("/pair/pending", headers={"Authorization": f"Bearer {COLLECTOR_TOKEN}"}).status_code == 403
    assert client.post(
        f"/pair/approve/{req_id}",
        headers={"Authorization": f"Bearer {COLLECTOR_TOKEN}", "X-IDM-Confirm": "approve-pairing"},
    ).status_code == 403

    # Admin lists pending without seeing code_challenge, and approves with confirmation header
    pending = client.get("/pair/pending", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"}).json()["pending"]
    assert len(pending) == 1 and "code_challenge" not in pending[0]
    assert client.post(
        f"/pair/approve/{req_id}",
        headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
    ).status_code == 400
    assert client.post(
        f"/pair/approve/{req_id}",
        headers={"Authorization": f"Bearer {ADMIN_TOKEN}", "X-IDM-Confirm": "approve-pairing"},
    ).status_code == 200

    # Claim delivers ONLY collector_token and burns ticket atomically
    claimed = client.post(
        "/pair/claim",
        headers={"Origin": EXT_ORIGIN},
        json={"request_id": req_id, "code_verifier": verifier},
    )
    assert claimed.status_code == 200
    body = claimed.json()
    assert body["status"] == "approved"
    assert body["collector_token"] == COLLECTOR_TOKEN
    assert ADMIN_TOKEN not in claimed.text

    # Second claim replay returns expired
    replay = client.post(
        "/pair/claim",
        headers={"Origin": EXT_ORIGIN},
        json={"request_id": req_id, "code_verifier": verifier},
    ).json()
    assert replay["status"] == "expired"

    # Wrong verifier immediately burns ticket against MITM brute-forcing
    v2 = secrets.token_urlsafe(32)
    c2 = hashlib.sha256(v2.encode("utf-8")).hexdigest()
    r2 = client.post(
        "/pair/request", headers={"Origin": EXT_ORIGIN}, json={"code_challenge": c2}
    ).json()["request_id"]
    client.post(
        f"/pair/approve/{r2}",
        headers={"Authorization": f"Bearer {ADMIN_TOKEN}", "X-IDM-Confirm": "approve-pairing"},
    )
    wrong_verifier = secrets.token_urlsafe(32)
    assert client.post(
        "/pair/claim",
        headers={"Origin": EXT_ORIGIN},
        json={"request_id": r2, "code_verifier": wrong_verifier},
    ).status_code == 403
    # Legitimate verifier sees burned/expired ticket after tampering attempt
    assert client.post(
        "/pair/claim",
        headers={"Origin": EXT_ORIGIN},
        json={"request_id": r2, "code_verifier": v2},
    ).json()["status"] == "expired"


def test_unified_static_ui_path_safety_and_single_use_desktop_bootstrap(tmp_path, monkeypatch):
    fake_dist = tmp_path / "dist"
    (fake_dist / "assets").mkdir(parents=True)
    (fake_dist / "index.html").write_text("<!DOCTYPE html><html><head><title>IDM</title></head><body>ok</body></html>", encoding="utf-8")
    (fake_dist / "assets" / "app-123.js").write_text("console.log('idm');", encoding="utf-8")
    secret_outside = tmp_path / "outside.txt"
    secret_outside.write_text("TOP_SECRET", encoding="utf-8")

    db_file = tmp_path / "desktop-unit.sqlite3"
    monkeypatch.setattr(db, "DB_PATH", db_file)
    monkeypatch.setenv("IDM_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("IDM_COLLECTOR_TOKEN", COLLECTOR_TOKEN)

    # Default API-only mode: GET / requires authentication (401) and /desktop/exchange is 404
    with TestClient(api.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api_only:
        assert api_only.get("/").status_code == 401
        assert api_only.post(
            "/desktop/exchange",
            headers={"Origin": UI_ORIGIN},
            json={"bootstrap_code": "x" * 43},
        ).status_code == 404

    # Unified desktop mode enabled
    monkeypatch.setenv("IDM_SERVE_FRONTEND", "1")
    monkeypatch.setenv("IDM_DESKTOP_MODE", "1")
    monkeypatch.setenv("IDM_FRONTEND_DIST", str(fake_dist))
    coord = PairingCoordinator()
    monkeypatch.setattr(api, "GLOBAL_PAIRING", coord)

    with TestClient(api.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as unified:
        home = unified.get("/")
        assert home.status_code == 200
        assert 'name="idm-same-origin-api"' in home.text
        assert unified.get("/assets/app-123.js").status_code == 200

        # Traversal attempts never escape fake_dist
        assert unified.get("/assets/..%2f..%2foutside.txt").status_code in {401, 404}
        assert unified.get("/items").status_code == 401

        nonce = coord.issue_desktop_bootstrap(UI_ORIGIN, ttl_seconds=30.0)
        # Extension origin cannot exchange a desktop bootstrap nonce
        assert unified.post(
            "/desktop/exchange",
            headers={"Origin": EXT_ORIGIN},
            json={"bootstrap_code": nonce},
        ).status_code == 403

        # Re-issue after burn-on-mismatch and verify valid single-use exchange
        nonce2 = coord.issue_desktop_bootstrap(UI_ORIGIN, ttl_seconds=30.0)
        ex_ok = unified.post(
            "/desktop/exchange",
            headers={"Origin": UI_ORIGIN},
            json={"bootstrap_code": nonce2},
        )
        assert ex_ok.status_code == 200
        assert ex_ok.json()["admin_token"] == ADMIN_TOKEN
        # Replay immediately rejected
        assert unified.post(
            "/desktop/exchange",
            headers={"Origin": UI_ORIGIN},
            json={"bootstrap_code": nonce2},
        ).status_code == 403


def test_desktop_launcher_headless_self_check_end_to_end():
    repo_root = Path(__file__).resolve().parents[3]
    res = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_desktop.py"), "--headless-check"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["desktop_self_check"] == "passed"
