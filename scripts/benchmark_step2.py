"""Reproducible Step 1 Refinement + Step 2 Local Inference & ONNX Benchmark.

Measures:
1. Step 1 Refined Surgical Single-Item Delete Latency on 100,000 items + FTS5 sidecar
2. Step 1 Refined Single-Pass CTE Attention Aggregation (7d 3,500 visits & 365d 150k visits)
3. Step 2 hybrid-concept-v2 (256-d) Cross-Lingual Semantic Recall & 100k Cosine Search
4. Step 2 Zero-Heavy-Dependency Experimental Pipeline Throughput (1,000 pages)
5. Step 2 Real C++ ONNX Runtime Inference Latency (when onnxruntime is installed)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _pct(samples: list[float], p: float) -> float:
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _stats(samples: list[float]) -> dict[str, float]:
    return {
        "min_ms": round(min(samples), 3),
        "p50_ms": round(statistics.median(samples), 3),
        "p95_ms": _pct(samples, 95),
        "p99_ms": _pct(samples, 99),
        "mean_ms": round(statistics.fmean(samples), 3),
    }


def run_step2_benchmark(num_items: int = 100_000, num_visits: int = 150_000) -> dict:
    with tempfile.TemporaryDirectory(prefix="idm-bench-step2-") as tmp:
        tmp_path = Path(tmp)
        db_file = tmp_path / "bench-step2-100k.sqlite3"
        os.environ["IDM_DB_PATH"] = str(db_file)

        from scripts.export_onnx_models import (
            write_synthetic_onnx_classifier_bundle,
            write_synthetic_onnx_embedder_bundle,
        )
        from src.hyh import db, local_inference
        from src.hyh.attention_metrics import build_attention_summary
        from src.hyh.ingestion_parsers import _vector_to_blob
        from src.hyh.local_analysis_pipeline import execute_local_lightweight_pipeline
        from src.hyh.local_inference import (
            DEFAULT_CONCEPT_EMBEDDING_DIM,
            DEFAULT_CONCEPT_EMBEDDING_MODEL,
            compute_concept_embedding,
        )
        from src.hyh.search_engine import (
            evict_item_from_search_index,
            remove_search_index,
            search_items,
            sync_fts_index,
        )

        db.DB_PATH = db_file
        db.init_db(Path(db.__file__).with_name("schema.sql"))

        topics = [
            ("edu", "github.com", "Rust 异步运行时 Tokio 调度器源码剖析", "深入理解 work-stealing 任务队列与协作式抢占延迟优化"),
            ("edu", "arxiv.org", "Transformer 长序列注意力机制 KV Cache 压缩", "提出混合精度量化与稀疏注意力块索引降低显存带宽"),
            ("news", "reuters.com", "Global Semiconductor Supply Chain Quarterly Update", "Foundry capacity utilization and wafer lithography equipment trends"),
            ("soc", "zhihu.com", "如何评价本地优先 Local-First 个人知识管理软件架构", "对比云端同步笔记与端侧 SQLite 向量检索的隐私和响应速度优势"),
            ("ent", "bilibili.com", "独立游戏引擎渲染管线与全局光照技术拆解", "实时光线追踪降噪滤波与体积雾着色器性能分析"),
        ]
        cross_lingual_needles = {
            21_500: (
                "edu",
                "https://arxiv.org/abs/edge-llm-int8",
                "Quantized LLM Edge Inference and Low-Latency Attention Kernels",
                "Achieving sub-10ms neural text embedding and INT8 ONNX Runtime execution on laptops.",
            ),
            64_200: (
                "edu",
                "https://dl.acm.org/doi/zero-trust-sandbox",
                "Zero-Trust Browser Extension Sandbox and Capability Token Security",
                "Preventing credential exfiltration and cross-origin privilege escalation.",
            ),
        }

        proto_vecs = [
            _vector_to_blob(compute_concept_embedding(f"{t[2]} {t[3]}"))
            for t in topics
        ]
        base_ts = 1_790_000_000_000

        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("BEGIN IMMEDIATE")

            item_batch, emb_batch = [], []
            for i in range(1, num_items + 1):
                ts = base_ts + i * 5000
                if i in cross_lingual_needles:
                    ch, url, title, body = cross_lingual_needles[i]
                    vec_blob = _vector_to_blob(compute_concept_embedding(f"{title} {body}"))
                else:
                    idx = i % len(topics)
                    ch, host, t_base, b_base = topics[idx]
                    url = f"https://{host}/item/{i}"
                    title = f"{t_base} #{i}"
                    body = f"{b_base} 样本 {i}"
                    vec_blob = proto_vecs[idx]
                item_batch.append((url, title, body, ts, "plugin", ch, f"uh_{i}", f"ch_{i}", ts))
                emb_batch.append((
                    i, vec_blob, DEFAULT_CONCEPT_EMBEDDING_MODEL, DEFAULT_CONCEPT_EMBEDDING_DIM, ts
                ))
                if len(item_batch) >= 10_000:
                    conn.executemany(
                        "INSERT INTO items(url, title, text, ts, source, channel, url_hash, content_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        item_batch,
                    )
                    conn.executemany(
                        "INSERT INTO embeddings(item_id, vector, model, dim, created_at) VALUES (?, ?, ?, ?, ?)",
                        emb_batch,
                    )
                    item_batch.clear()
                    emb_batch.clear()

            visit_batch = []
            for v in range(num_visits):
                item_id = (v % num_items) + 1
                visited_at = base_ts + v * 3500
                dwell = 185_000 if v % 5 == 0 else (9_000 if v % 3 == 0 else 48_000)
                scroll = 25 + (v % 76)
                visit_batch.append((item_id, visited_at, dwell, scroll, "plugin", visited_at))
                if len(visit_batch) >= 15_000:
                    conn.executemany(
                        "INSERT OR IGNORE INTO page_visits(item_id, visited_at, active_dwell_ms, max_scroll_pct, source, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        visit_batch,
                    )
                    visit_batch.clear()
            conn.commit()

            # 1. Refined FTS5 bulk build time (automerge=8 + disposable sync=OFF)
            t0 = time.perf_counter()
            sync_fts_index(conn, db_file)
            fts_build_ms = round((time.perf_counter() - t0) * 1000, 1)

            # Warm 256-d vector cache & verify 100% zero-char-overlap Chinese -> English needle recall in 100k!
            t_cold = time.perf_counter()
            zh_to_en = search_items(
                conn,
                db_file,
                query="零信任沙箱密钥鉴权网络安全漏洞防护",
                mode="semantic",
                limit=5,
                decode_json_fn=lambda x: None,
            )
            vec_256d_cold_ms = round((time.perf_counter() - t_cold) * 1000, 1)
            cross_lingual_top1_hit = (
                len(zh_to_en["items"]) > 0 and zh_to_en["items"][0]["id"] == 64_200
            )

            # 2. 100k x 256-d Cosine Semantic Search Latency
            sem256_samples = []
            for q in (
                "端侧大模型 INT8 量化推理低延迟",
                "零信任沙箱密钥安全鉴权",
                "半导体光刻机晶圆产能",
                "异步协程调度器并发",
                "实时光线追踪着色器",
            ):
                for _ in range(5):
                    ts_q = time.perf_counter()
                    search_items(conn, db_file, query=q, mode="semantic", limit=20, decode_json_fn=lambda x: None)
                    sem256_samples.append((time.perf_counter() - ts_q) * 1000)

            # 3. Surgical Single-Item Eviction on 100k library + immediate post-delete query!
            evict_samples = []
            post_evict_query_samples = []
            for del_id in (500, 1_500, 2_500, 3_500, 4_500):
                t_ev = time.perf_counter()
                rev_before = conn.execute("SELECT database_id, revision FROM items_revision WHERE singleton = 1").fetchone()
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM items WHERE id = ?", (del_id,))
                conn.commit()
                rev_after = int(conn.execute("SELECT revision FROM items_revision WHERE singleton = 1").fetchone()[0])
                max_after = int(conn.execute("SELECT MAX(id) FROM items").fetchone()[0])
                evict_item_from_search_index(
                    db_file,
                    item_id=del_id,
                    database_id=str(rev_before["database_id"]),
                    old_revision=int(rev_before["revision"]),
                    new_revision=rev_after,
                    new_max_id=max_after,
                )
                evict_samples.append((time.perf_counter() - t_ev) * 1000)

                t_pq = time.perf_counter()
                search_items(conn, db_file, query="Tokio 调度器", mode="hybrid", limit=20, decode_json_fn=lambda x: None)
                post_evict_query_samples.append((time.perf_counter() - t_pq) * 1000)

            # 4. Refined Single-Pass CTE Attention Aggregation (7d 3,500 visits & 365d 150k visits)
            win_to = base_ts + num_visits * 3500
            att_7d, att_365d = [], []
            for _ in range(8):
                t0 = time.perf_counter()
                build_attention_summary(conn, from_ts=win_to - 3500 * 3500, to_ts=win_to, days=7, tz_offset_minutes=480)
                att_7d.append((time.perf_counter() - t0) * 1000)
            for _ in range(4):
                t0 = time.perf_counter()
                build_attention_summary(conn, from_ts=base_ts, to_ts=win_to, days=365, tz_offset_minutes=480)
                att_365d.append((time.perf_counter() - t0) * 1000)

            # 5. Local Experimental Analysis Pipeline on 1,000 records
            sample_1k = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, url, title, text, ts, channel, created_at FROM items ORDER BY id ASC LIMIT 1000"
                ).fetchall()
            ]
            pipe_samples = []
            for _ in range(4):
                t0 = time.perf_counter()
                res = execute_local_lightweight_pipeline(sample_1k, db_path=db_file)
                assert res["ok"] is True
                _ = res["evaluator"].evaluate(res["df3"]).to_dict()
                pipe_samples.append((time.perf_counter() - t0) * 1000)

            # 6. Optional Real C++ ONNX Runtime Latency (when onnxruntime is installed in current Python)
            onnx_metrics = None
            if local_inference._ort is not None:
                emb_dir = tmp_path / "ort_emb"
                cls_dir = tmp_path / "ort_cls"
                write_synthetic_onnx_embedder_bundle(emb_dir, dim=128, quantized_name=True)
                write_synthetic_onnx_classifier_bundle(
                    cls_dir,
                    id2label={0: "News", 1: "Entertainment", 2: "Learning", 3: "Social", 4: "Shopping", 5: "Tools", 6: "Other"},
                    positive_tokens_by_class={2: ["rust", "onnx", "推", "理"]},
                    hidden_dim=64,
                )
                ort_emb = local_inference.OnnxTextEmbedder(emb_dir)
                ort_cls = local_inference.OnnxSequenceClassifier(cls_dir)
                single_emb_ms, batch32_emb_ms, batch32_cls_ms = [], [], []
                batch32_texts = ["Rust ONNX INT8 大模型端侧推理低延迟量化优化 #" + str(k) for k in range(32)]
                for _ in range(25):
                    t0 = time.perf_counter()
                    ort_emb.encode_batch(["Rust ONNX INT8 大模型端侧推理"])
                    single_emb_ms.append((time.perf_counter() - t0) * 1000)

                    t0 = time.perf_counter()
                    ort_emb.encode_batch(batch32_texts, batch_size=32)
                    batch32_emb_ms.append((time.perf_counter() - t0) * 1000)

                    t0 = time.perf_counter()
                    ort_cls.predict_batch(batch32_texts, batch_size=32)
                    batch32_cls_ms.append((time.perf_counter() - t0) * 1000)
                onnx_metrics = {
                    "onnxruntime_version": getattr(local_inference._ort, "__version__", "unknown"),
                    "providers": list(local_inference._ort.get_available_providers()),
                    "single_query_embed_128d": _stats(single_emb_ms),
                    "batch32_embed_128d": _stats(batch32_emb_ms),
                    "batch32_classify_7way": _stats(batch32_cls_ms),
                }

            return {
                "dataset": {
                    "items": num_items,
                    "embedding_model": DEFAULT_CONCEPT_EMBEDDING_MODEL,
                    "embedding_dim": DEFAULT_CONCEPT_EMBEDDING_DIM,
                    "page_visits": num_visits,
                    "fts5_rebuild_ms": fts_build_ms,
                    "vector_256d_100k_cold_load_ms": vec_256d_cold_ms,
                    "cross_lingual_zh_to_en_top1_recalled": cross_lingual_top1_hit,
                },
                "latencies": {
                    "vector_100k_256d_semantic_search": _stats(sem256_samples),
                    "surgical_1_of_100k_delete_eviction": _stats(evict_samples),
                    "immediate_post_delete_hybrid_search": _stats(post_evict_query_samples),
                    "attention_7d_3500_visits_cte": _stats(att_7d),
                    "attention_365d_150k_visits_cte": _stats(att_365d),
                    "local_experimental_pipeline_1000_items": _stats(pipe_samples),
                },
                "real_onnxruntime": onnx_metrics,
            }
        finally:
            conn.close()
            remove_search_index(db_file)


if __name__ == "__main__":
    print(json.dumps(run_step2_benchmark(), ensure_ascii=False, indent=2))
