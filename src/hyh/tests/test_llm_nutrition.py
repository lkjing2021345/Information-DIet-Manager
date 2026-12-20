"""Contract, SSRF security, secret masking, and sidecar lifecycle tests for AI Nutritionist."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import pytest

from src.hyh import db
from src.hyh.app import app


ADMIN_KEY = "a" * 44
COLLECTOR_KEY = "c" * 44


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "nutrition_test.sqlite3"
    monkeypatch.setenv("IDM_DB_PATH", str(db_file))
    monkeypatch.setenv("IDM_ADMIN_TOKEN", ADMIN_KEY)
    monkeypatch.setenv("IDM_COLLECTOR_TOKEN", COLLECTOR_KEY)
    monkeypatch.setattr(db, "DB_PATH", db_file)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        yield client, db_file


@pytest.fixture()
def local_ollama_stub():
    state = {"chat_calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/api/tags":
                payload = {"models": [{"name": "qwen2.5:3b"}, {"name": "gemma2:2b"}]}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/api/chat":
                state["chat_calls"] += 1
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                inner_json = {
                    "diet_quality": "whole_food",
                    "sodium_level": 12,
                    "category": "Entertainment",
                    "refined_tags": ["#电影声学", "沙丘2", "IMAX摄影", "电影声学"],
                    "one_line_essence": "拆解了低频声场与沙漠构图如何共同建立叙事沉浸感，论据扎实。",
                    "digestion_tip": "适合搭配影片原声细读，不必匆忙略过。",
                }
                reply = {
                    "message": {
                        "role": "assistant",
                        "content": f"<think>先评估营养密度与情绪盐分</think>\n```json\n{json.dumps(inner_json, ensure_ascii=False)}\n```",
                    }
                }
                body = json.dumps(reply, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()


def test_collector_cannot_access_nutrition_endpoints_and_default_is_disabled(isolated_client):
    client, _ = isolated_client
    admin_headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    collector_headers = {"Authorization": f"Bearer {COLLECTOR_KEY}"}

    for method, path in [
        ("GET", "/nutrition/config"),
        ("POST", "/nutrition/config"),
        ("POST", "/nutrition/analyze/1"),
        ("POST", "/nutrition/analyze_batch"),
    ]:
        res = client.request(method, path, headers=collector_headers, json={})
        assert res.status_code == 403

    cfg = client.get("/nutrition/config", headers=admin_headers).json()
    assert cfg["provider"] == "disabled"
    assert cfg["enabled"] is False
    assert cfg["has_api_key"] is False
    assert cfg["experimental"] is True


def test_ssrf_tls_and_secret_masking_boundaries(isolated_client):
    client, _ = isolated_client
    headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    confirm_headers = {**headers, "X-IDM-Confirm": "update-llm-config"}

    # Missing confirmation header is rejected
    assert client.post("/nutrition/config", headers=headers, json={"provider": "ollama"}).status_code == 400

    # Ollama rejects non-loopback hosts
    for bad_ollama in ["https://api.deepseek.com", "http://192.168.1.20:11434", "http://10.0.0.2:11434"]:
        res = client.post(
            "/nutrition/config",
            headers=confirm_headers,
            json={"provider": "ollama", "base_url": bad_ollama},
        )
        assert res.status_code == 400

    # OpenAI-compatible rejects remote without explicit allow_remote_api, plain HTTP, and private/metadata IPs
    assert client.post(
        "/nutrition/config",
        headers=confirm_headers,
        json={"provider": "openai_compatible", "base_url": "https://api.deepseek.com/v1", "allow_remote_api": False},
    ).status_code == 400
    assert client.post(
        "/nutrition/config",
        headers=confirm_headers,
        json={"provider": "openai_compatible", "base_url": "http://api.deepseek.com/v1", "allow_remote_api": True},
    ).status_code == 400
    for ssrf_ip in ["https://169.254.169.254/v1", "https://192.168.1.1/v1", "https://10.0.0.8/v1"]:
        assert client.post(
            "/nutrition/config",
            headers=confirm_headers,
            json={"provider": "openai_compatible", "base_url": ssrf_ip, "allow_remote_api": True},
        ).status_code == 400

    # Valid remote HTTPS BYOK stores key safely and never echoes raw secret back
    secret_key = "sk-synthetic_secret_token_for_unit_test_9876"
    saved = client.post(
        "/nutrition/config",
        headers=confirm_headers,
        json={
            "provider": "openai_compatible",
            "base_url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
            "allow_remote_api": True,
            "api_key": secret_key,
        },
    )
    assert saved.status_code == 200
    raw_body = saved.text
    assert secret_key not in raw_body
    body = saved.json()
    assert body["has_api_key"] is True
    assert body["api_key_masked"] == "sk-••••9876"

    # Updating model without resending api_key preserves stored secret
    updated = client.post(
        "/nutrition/config",
        headers=confirm_headers,
        json={
            "provider": "openai_compatible",
            "base_url": "https://api.deepseek.com/v1",
            "model": "deepseek-reasoner",
            "allow_remote_api": True,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["has_api_key"] is True
    assert updated.json()["model"] == "deepseek-reasoner"


def test_end_to_end_local_ollama_enrichment_cache_and_deletion_hygiene(isolated_client, local_ollama_stub):
    client, db_file = isolated_client
    ollama_url, state = local_ollama_stub
    headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    confirm_headers = {**headers, "X-IDM-Confirm": "update-llm-config"}

    # Seed two synthetic items + dwell visit on item 2
    for idx, url in enumerate(["https://example.test/skim", "https://douban.example.test/review/dune2"], start=1):
        res = client.post(
            "/collect",
            headers=headers,
            json={
                "url": url,
                "title": f"Synthetic Title {idx}",
                "text": "Synthetic article content for nutrition test. " * 8,
                "ts": 1790208000000 + idx * 1000,
                "source": "plugin",
            },
        )
        assert res.status_code == 200

    assert client.post(
        "/collect/visit",
        headers=headers,
        json={
            "url": "https://douban.example.test/review/dune2",
            "visited_at": 1790208002000,
            "active_dwell_ms": 180000,
            "max_scroll_pct": 88,
        },
    ).status_code == 200

    # Configure local Ollama & probe models
    cfg_res = client.post(
        "/nutrition/config",
        headers=confirm_headers,
        json={"provider": "ollama", "base_url": ollama_url, "model": "qwen2.5:3b"},
    )
    assert cfg_res.status_code == 200
    assert cfg_res.json()["ollama_detected"] is True
    assert "qwen2.5:3b" in cfg_res.json()["ollama_models"]

    # Analyze item 2 -> parses <think> + code fence, deduplicates tags, caches result
    r1 = client.post("/nutrition/analyze/2", headers=headers)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["cached"] is False
    assert d1["nutrition"]["diet_quality"] == "whole_food"
    assert d1["nutrition"]["sodium_level"] == 12
    assert d1["nutrition"]["refined_tags"] == ["电影声学", "沙丘2", "IMAX摄影"]
    assert state["chat_calls"] == 1

    # Second call hits content_hash cache without invoking LLM again
    r2 = client.post("/nutrition/analyze/2", headers=headers)
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert state["chat_calls"] == 1

    # GET /items without include_nutrition omits 'nutrition'; with include_nutrition=true attaches it
    plain_items = client.get("/items", headers=headers).json()["items"]
    assert "nutrition" not in plain_items[0]
    rich_items = client.get("/items?include_nutrition=true", headers=headers).json()["items"]
    by_id = {it["id"]: it for it in rich_items}
    assert by_id[2]["nutrition"]["diet_quality"] == "whole_food"
    assert by_id[1]["nutrition"] is None

    # Batch analyze processes remaining unanalyzed item 1 while reusing cache for item 2
    batch = client.post("/nutrition/analyze_batch", headers=headers, json={"limit": 5, "scope": "priority"})
    assert batch.status_code == 200
    assert batch.json()["analyzed"] == 1
    assert batch.json()["analyzed_total"] == 2
    assert state["chat_calls"] == 2

    # Deleting item 2 evicts its nutrition card; deleting all removes nutrition sidecar cleanly
    assert client.delete("/items/2", headers={**headers, "X-IDM-Confirm": "delete-record"}).status_code == 200
    assert client.get("/nutrition/config", headers=headers).json()["analyzed_count"] == 1
    assert client.delete("/data", headers={**headers, "X-IDM-Confirm": "delete-all"}).status_code == 200
    assert client.get("/nutrition/config", headers=headers).json()["analyzed_count"] == 0
    assert not Path(str(db_file) + ".nutrition.sqlite3").exists()
