"""Tests for Step 1 surgical eviction & Step 2 ONNX Runtime / bilingual inference."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from scripts.export_onnx_models import (
    write_synthetic_onnx_classifier_bundle,
    write_synthetic_onnx_embedder_bundle,
)
from src.hyh import app as api, db, local_inference, search_engine
from src.hyh.ingestion_parsers import EMBEDDING_DIM, EMBEDDING_MODEL, _hashed_chargram_embedding, _vector_to_blob

ADMIN_TOKEN = "a" * 43
COLLECTOR_TOKEN = "c" * 43
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
BASE_TS = 1_790_500_000_000


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "step2-verify.sqlite3"
    monkeypatch.setattr(db, "DB_PATH", db_file)
    monkeypatch.setenv("IDM_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("IDM_COLLECTOR_TOKEN", COLLECTOR_TOKEN)
    with TestClient(api.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as c:
        yield c
    search_engine.remove_search_index(db_file)


def test_surgical_single_item_delete_keeps_fts5_sidecar_warm_and_purges_deleted_item(client):
    batch = [
        {
            "url": "https://arxiv.org/abs/2612.0001",
            "title": "端侧 ONNX INT8 动态量化与混合检索架构",
            "text": "利用算子融合与注意力掩码均值池化实现毫秒级本地推理",
            "ts": BASE_TS + 1000,
            "source": "plugin",
            "channel": "edu",
        },
        {
            "url": "https://github.com/idm-lab/surgical-eviction",
            "title": "SQLite FTS5 单条删除增量剔除方案",
            "text": "避免十万级侧车索引全量重建，保持亚毫秒级响应",
            "ts": BASE_TS + 2000,
            "source": "plugin",
            "channel": "edu",
        },
        {
            "url": "https://example.invalid/shopping-deal",
            "title": "机械键盘双十一旗舰店促销清单",
            "text": "电商优惠券满减与轴体手感开箱测评",
            "ts": BASE_TS + 3000,
            "source": "import",
            "channel": "other",
        },
    ]
    assert client.post("/collect/batch", headers=ADMIN_HEADERS, json={"items": batch}).status_code == 200

    # Warm FTS5 sidecar and vector cache
    hit_before = client.get(
        "/items/search", headers=ADMIN_HEADERS, params={"q": "增量剔除方案", "mode": "hybrid"}
    ).json()
    assert hit_before["total"] >= 1
    sidecar_path = search_engine.fts_sidecar_path(db.DB_PATH)
    assert sidecar_path.exists()

    target_id = next(
        r["id"]
        for r in client.get("/items", headers=ADMIN_HEADERS).json()["items"]
        if "surgical-eviction" in r["url"]
    )
    del_res = client.delete(
        f"/items/{target_id}",
        headers={**ADMIN_HEADERS, "X-IDM-Confirm": "delete-record"},
    )
    assert del_res.status_code == 200

    # Sidecar stays warm (not unlinked) while the deleted item is completely purged from both FTS & vectors
    assert sidecar_path.exists()
    fts_after = client.get(
        "/items/search", headers=ADMIN_HEADERS, params={"q": "增量剔除方案", "mode": "fts"}
    ).json()
    assert all(r["id"] != target_id for r in fts_after["items"])
    sem_after = client.get(
        "/items/search", headers=ADMIN_HEADERS, params={"q": "增量剔除方案", "mode": "semantic"}
    ).json()
    assert all(r["id"] != target_id for r in sem_after["items"])

    # Surviving records remain immediately searchable
    surviving = client.get(
        "/items/search", headers=ADMIN_HEADERS, params={"q": "ONNX INT8 动态量化", "mode": "hybrid"}
    ).json()
    assert surviving["total"] >= 1


def test_cross_lingual_concept_embeddings_legacy_compat_reindex_and_zero_dep_visualization(client):
    pages = [
        {
            "url": "https://arxiv.org/abs/llm-edge",
            "title": "LLM Quantization and KV Cache Inference Optimization",
            "text": "Breakthrough efficient INT8 transformer deployment on local CPU hardware.",
            "ts": BASE_TS + 10_000,
            "source": "plugin",
            "channel": "edu",
        },
        {
            "url": "https://github.com/rust-lang/tokio",
            "title": "Tokio Async Runtime Work-Stealing Scheduler",
            "text": "Reliable high-concurrency systems programming with zero-copy buffers.",
            "ts": BASE_TS + 20_000,
            "source": "plugin",
            "channel": "edu",
        },
        {
            "url": "https://reuters.com/tech/wafer",
            "title": "Global Semiconductor Wafer Lithography Supply Report",
            "text": "Foundry EUV equipment utilization and chip packaging capacity.",
            "ts": BASE_TS + 30_000,
            "source": "import",
            "channel": "news",
        },
        {
            "url": "https://bilibili.com/video/BV1raytrace",
            "title": "独立游戏引擎实时光线追踪着色器拆解",
            "text": "优秀流畅的全局光照渲染管线干货推荐。",
            "ts": BASE_TS + 40_000,
            "source": "plugin",
            "channel": "ent",
        },
        {
            "url": "https://weibo.com/rumor-thread",
            "title": "深夜社交热榜谣言与焦虑情绪吐槽",
            "text": "令人焦虑崩溃的标题党虚假消息引发骂战与恐慌。",
            "ts": BASE_TS + 50_000,
            "source": "plugin",
            "channel": "soc",
        },
    ]
    assert client.post("/collect/batch", headers=ADMIN_HEADERS, json={"items": pages}).status_code == 200

    # Cross-lingual pure Chinese query recalls pure English LLM Quantization article via hybrid-concept-v2!
    cross_hit = client.get(
        "/items/search",
        headers=ADMIN_HEADERS,
        params={"q": "大模型推理量化端侧优化", "mode": "semantic", "limit": 3},
    ).json()
    assert cross_hit["embedding_model"] == "hybrid-concept-v2"
    assert cross_hit["total"] >= 1
    assert cross_hit["items"][0]["url"] == "https://arxiv.org/abs/llm-edge"

    # Simulate a legacy database containing hash-chargram-v1 (128-d) rows before reindexing
    with db.get_conn() as conn:
        rows = conn.execute("SELECT id, title, text FROM items").fetchall()
        for r in rows:
            vec128 = _hashed_chargram_embedding(f"{r['title']} {r['text']}", dim=EMBEDDING_DIM)
            conn.execute(
                "UPDATE embeddings SET vector = ?, model = ?, dim = ? WHERE item_id = ?",
                (_vector_to_blob(vec128), EMBEDDING_MODEL, EMBEDDING_DIM, int(r["id"])),
            )
    search_engine.invalidate_vector_cache(db.DB_PATH)

    status_before = client.get("/inference/status", headers=ADMIN_HEADERS).json()
    assert status_before["embedding"]["needs_reindex"] == 5

    # Legacy 128-d semantic search still works seamlessly before reindexing
    legacy_sem = client.get(
        "/items/search",
        headers=ADMIN_HEADERS,
        params={"q": "Lithography Supply", "mode": "semantic"},
    ).json()
    assert legacy_sem["embedding_model"] == EMBEDDING_MODEL
    assert legacy_sem["total"] >= 1

    # Reindex upgrades all 5 items to hybrid-concept-v2 (256-d)
    reidx = client.post("/embeddings/reindex", headers=ADMIN_HEADERS).json()
    assert reidx["reindexed"] == 5 and reidx["remaining"] == 0 and reidx["dim"] == 256

    status_after = client.get("/inference/status", headers=ADMIN_HEADERS).json()
    assert status_after["embedding"]["needs_reindex"] == 0
    assert status_after["embedding"]["indexed_active_model"] == 5

    # Zero-heavy-dependency experimental pipeline powers /dashboard/visualization and /analyze/run_full!
    vis = client.get(
        "/dashboard/visualization",
        headers=ADMIN_HEADERS,
        params={"from_ts": BASE_TS, "to_ts": BASE_TS + 100_000},
    ).json()
    assert vis["analysis_status"] == "ready"
    assert vis["window"]["processed_count"] == 5
    assert sum(vis["category_counts"].values()) == 5
    assert len(vis["global"]["time_series"]) >= 1

    full_res = client.post(
        "/analyze/run_full",
        headers=ADMIN_HEADERS,
        params={"from_ts": BASE_TS, "to_ts": BASE_TS + 100_000, "force": True},
    )
    assert full_res.status_code == 200
    full_body = full_res.json()["result"]
    assert full_body["experimental"] is True
    assert full_body["analysis_status"] == "ready"
    assert full_body["sentiment_count"] == 5
    assert full_body["comparison_count"] == 4
    assert "overall_score" in full_body["quick_evaluation"]


def test_onnx_tokenizer_and_onnx_embedder_classifier_integration(tmp_path, monkeypatch):
    emb_dir = tmp_path / "models" / "embedding"
    cls_dir = tmp_path / "models" / "classifier"
    sent_dir = tmp_path / "models" / "sentiment"

    write_synthetic_onnx_embedder_bundle(emb_dir, dim=64, quantized_name=True)
    write_synthetic_onnx_classifier_bundle(
        cls_dir,
        id2label={0: "News", 1: "Entertainment", 2: "Learning", 3: "Social", 4: "Shopping", 5: "Tools", 6: "Other"},
        positive_tokens_by_class={2: ["rust", "onnx", "算", "法"], 1: ["游", "戏"]},
    )
    write_synthetic_onnx_classifier_bundle(
        sent_dir,
        id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
        positive_tokens_by_class={2: ["优", "秀", "great"], 0: ["崩", "溃", "crash"]},
    )

    # Verify pure-stdlib LightweightTokenizer (both vocab.txt and tokenizer.json)
    tok = local_inference.LightweightTokenizer(emb_dir, max_length=32)
    batch_enc = tok.encode_batch(["Rust ONNX 大模型推理", "游戏"])
    assert batch_enc["input_ids"].shape[0] == 2
    assert int(batch_enc["attention_mask"][0].sum()) > int(batch_enc["attention_mask"][1].sum())

    tok_json_dir = tmp_path / "tok_json_model"
    tok_json_dir.mkdir()
    (tok_json_dir / "tokenizer.json").write_text(
        json.dumps({
            "model": {"vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "quantum": 4, "##ize": 5, "量": 6}},
            "added_tokens": [{"id": 7, "content": "[MASK]"}],
        }),
        encoding="utf-8",
    )
    tok2 = local_inference.LightweightTokenizer(tok_json_dir, max_length=16)
    enc2 = tok2.encode_batch(["quantumize 量"])
    assert enc2["input_ids"][0].tolist()[:4] == [2, 4, 5, 6]

    # If real onnxruntime is not in the minimal test lock, install a deterministic ORT session stub
    if local_inference._ort is None:
        class FakeInput:
            def __init__(self, name: str):
                self.name = name

        class FakeSessionOptions:
            graph_optimization_level = None
            intra_op_num_threads = 1
            inter_op_num_threads = 1

        class FakeGraphOpt:
            ORT_ENABLE_ALL = 99

        class FakeInferenceSession:
            def __init__(self, model_path: str, **_kwargs):
                self.model_path = Path(model_path)
                cfg = self.model_path.parent / "config.json"
                self.num_labels = len(json.loads(cfg.read_text(encoding="utf-8"))["id2label"]) if cfg.is_file() else 0

            def get_inputs(self):
                return [FakeInput("input_ids"), FakeInput("attention_mask")]

            def run(self, _out_names, feed):
                ids = np.asarray(feed["input_ids"], dtype=np.int64)
                bsz, seq = ids.shape
                if self.num_labels > 0:
                    logits = np.zeros((bsz, self.num_labels), dtype=np.float32)
                    for b in range(bsz):
                        cls_idx = int(ids[b].sum()) % self.num_labels
                        logits[b, cls_idx] = 4.0
                    return [logits]
                hidden = np.zeros((bsz, seq, 64), dtype=np.float32)
                for b in range(bsz):
                    for s in range(seq):
                        tid = int(ids[b, s])
                        if tid > 3:
                            hidden[b, s, tid % 64] = 1.0
                return [hidden]

        fake_ort = types.SimpleNamespace(
            SessionOptions=FakeSessionOptions,
            GraphOptimizationLevel=FakeGraphOpt,
            get_available_providers=lambda: ["CPUExecutionProvider"],
            InferenceSession=FakeInferenceSession,
        )
        monkeypatch.setattr(local_inference, "_ort", fake_ort)

    monkeypatch.setenv("IDM_EMBEDDING_MODEL_PATH", str(emb_dir))
    monkeypatch.setenv("IDM_CLASSIFIER_MODEL_PATH", str(cls_dir))
    monkeypatch.setenv("IDM_SENTIMENT_MODEL_PATH", str(sent_dir))
    monkeypatch.setattr(local_inference, "_CACHED_ONNX_EMBEDDER_KEY", None)
    monkeypatch.setattr(local_inference, "_CACHED_ONNX_EMBEDDER", None)

    vecs, model_id, dim = local_inference.embed_texts(["Rust ONNX 大模型推理", "游戏娱乐视频"])
    assert model_id == "onnx:bge-micro-zh-int8:64"
    assert dim == 64
    assert len(vecs) == 2 and len(vecs[0]) == 64
    assert pytest.approx(sum(x * x for x in vecs[0]), rel=1e-5) == 1.0

    # End-to-end local analysis pipeline running through ONNX embedder + ONNX classifier + ONNX sentiment
    sample_rows = [
        {"id": i + 1, "ts": BASE_TS + i * 1000, "title": f"Unmatched custom note {i}", "text": "优秀算法研究", "url": f"https://custom.invalid/{i}", "channel": "web"}
        for i in range(5)
    ]
    out = api.execute_local_lightweight_pipeline(sample_rows, db_path=tmp_path / "onnx.sqlite3")
    assert out["ok"] is True
    report = out["evaluator"].quick_evaluate(out["df3"])
    assert report["engine"]["classifier"] == "onnxruntime"
    assert report["engine"]["sentiment"] == "onnxruntime"
    assert report["engine"]["embedding"] == "onnx:bge-micro-zh-int8:64"
