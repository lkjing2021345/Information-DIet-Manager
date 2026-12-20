"""Reproducible 100,000-record synthetic benchmark for Step 1 search & attention engine.

Never touches personal data; runs in an isolated temporary directory and cleans up.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sqlite3
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _percentile(samples: list[float], pct: float) -> float:
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _stats(samples: list[float]) -> dict[str, float]:
    return {
        "min_ms": round(min(samples), 3),
        "p50_ms": round(statistics.median(samples), 3),
        "p95_ms": _percentile(samples, 95),
        "p99_ms": _percentile(samples, 99),
        "mean_ms": round(statistics.fmean(samples), 3),
    }


def run_benchmark(num_items: int = 100_000, num_visits: int = 150_000) -> dict:
    with tempfile.TemporaryDirectory(prefix="idm-bench-step1-") as tmp:
        db_file = Path(tmp) / "bench-100k.sqlite3"
        os.environ["IDM_DB_PATH"] = str(db_file)

        from src.hyh import db
        from src.hyh.attention_metrics import build_attention_summary
        from src.hyh.ingestion_parsers import (
            EMBEDDING_DIM,
            EMBEDDING_MODEL,
            _hashed_chargram_embedding,
            _vector_to_blob,
        )
        from src.hyh.search_engine import (
            find_related_items,
            fts_prefilter_ids,
            remove_search_index,
            search_items,
            sync_fts_index,
        )

        db.DB_PATH = db_file
        db.init_db(Path(db.__file__).with_name("schema.sql"))

        rng = random.Random(20261204)
        topics = [
            ("edu", "github.com", "Rust 异步运行时 Tokio 调度器源码剖析", "深入理解 work-stealing 任务队列与协作式抢占延迟优化"),
            ("edu", "arxiv.org", "Transformer 长序列注意力机制 KV Cache 压缩", "提出混合精度量化与稀疏注意力块索引降低显存带宽"),
            ("news", "reuters.com", "Global Semiconductor Supply Chain Quarterly Update", "Foundry capacity utilization and wafer lithography equipment trends"),
            ("soc", "zhihu.com", "如何评价本地优先 Local-First 个人知识管理软件架构", "对比云端同步笔记与端侧 SQLite 向量检索的隐私和响应速度优势"),
            ("ent", "bilibili.com", "独立游戏引擎渲染管线与全局光照技术拆解", "实时光线追踪降噪滤波与体积雾着色器性能分析"),
        ]
        rare_needles = {
            17_421: ("edu", "https://arxiv.org/abs/needle-hypergraph", "超图对比学习在信息饮食免疫系统中的应用", "利用超图稀疏编码检测同质化推荐茧房与跨模态偏差"),
            58_903: ("edu", "https://github.com/idm-lab/fts5-hybrid-rrf", "SQLite FTS5 Trigram 与本地向量 RRF 混合检索实现", "十万级网页记录毫秒级精确召回与余弦相似度重排方案"),
            89_112: ("soc", "https://zhihu.com/question/attention-sovereignty", "数字极简主义与注意力主权恢复实验报告", "记录主动深度精读时长与碎片化高频切换指标的长期变化"),
        }

        base_ts = 1_790_000_000_000
        # Pre-compute prototype embeddings to keep synthetic 100k fixture setup fast (~4s)
        proto_vecs = [
            _vector_to_blob(_hashed_chargram_embedding(f"{t[2]} {t[3]}", dim=EMBEDDING_DIM))
            for t in topics
        ]

        t_seed_start = time.perf_counter()
        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("BEGIN IMMEDIATE")

            item_batch = []
            emb_batch = []
            for i in range(1, num_items + 1):
                ts = base_ts + i * 5000
                if i in rare_needles:
                    ch, url, title, body = rare_needles[i]
                    vec_blob = _vector_to_blob(_hashed_chargram_embedding(f"{title} {body}", dim=EMBEDDING_DIM))
                elif i % 1_000 == 0:
                    ch, host = "edu", "rust-lang.org"
                    url = f"https://{host}/simd-kernel/{i}"
                    title = f"AVX512 向量化算子与零拷贝内存池调优 #{i}"
                    body = f"针对高吞吐流式解析器的 SIMD 指令级并行与 cache-line 对齐实验 {i}"
                    vec_blob = proto_vecs[0]
                elif i % 500 == 0:
                    ch, host = "news", "arstechnica.com"
                    url = f"https://{host}/euv-pellicle/{i}"
                    title = f"High-NA EUV Pellicle Thermal Transmittance Report #{i}"
                    body = f"Sub-2nm node stochastic defect mitigation and resist outgassing metrics {i}"
                    vec_blob = proto_vecs[2]
                else:
                    idx = i % len(topics)
                    ch, host, t_base, b_base = topics[idx]
                    url = f"https://{host}/item/{i}"
                    title = f"{t_base} #{i}"
                    body = f"{b_base} 样本编号 {i} 附加合成段落数据。"
                    vec_blob = proto_vecs[idx]

                item_batch.append((url, title, body, ts, "plugin", ch, f"uh_{i}", f"ch_{i}", ts))
                emb_batch.append((i, vec_blob, EMBEDDING_MODEL, EMBEDDING_DIM, ts))

                if len(item_batch) >= 10_000:
                    conn.executemany(
                        """
                        INSERT INTO items(url, title, text, ts, source, channel, url_hash, content_hash, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        item_batch,
                    )
                    conn.executemany(
                        """
                        INSERT INTO embeddings(item_id, vector, model, dim, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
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
                        """
                        INSERT OR IGNORE INTO page_visits(item_id, visited_at, active_dwell_ms, max_scroll_pct, source, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        visit_batch,
                    )
                    visit_batch.clear()

            conn.commit()
            t_seed_ms = round((time.perf_counter() - t_seed_start) * 1000, 1)

            # 1. Initial FTS5 sidecar build time for 100,000 rows
            t_idx_start = time.perf_counter()
            sync_fts_index(conn, db_file)
            fts_build_ms = round((time.perf_counter() - t_idx_start) * 1000, 1)

            selective_queries = [
                "超图对比学习",
                "RRF 混合检索",
                "注意力主权恢复",
                "AVX512 向量化算子",
                "High-NA EUV Pellicle",
                "不存在的稀有检索词XYZ",
            ]
            broad_queries = [
                "Lithography",
                "Tokio 调度器",
                "KV Cache 压缩",
            ]
            queries = selective_queries + broad_queries

            # 2. Baseline raw SQLite LIKE full-table scan vs FTS5 pre-filtered exact substring search
            like_selective_samples = []
            fts_selective_samples = []
            like_all_samples = []
            fts_all_samples = []
            for _ in range(4):
                for q in queries:
                    is_selective = q in selective_queries
                    pat = f"%{q}%"
                    t0 = time.perf_counter()
                    like_hits = conn.execute(
                        "SELECT id FROM items WHERE (title LIKE ? OR url LIKE ? OR COALESCE(text,'') LIKE ?) ORDER BY id DESC LIMIT 50",
                        (pat, pat, pat),
                    ).fetchall()
                    dt_like = (time.perf_counter() - t0) * 1000
                    like_all_samples.append(dt_like)
                    if is_selective:
                        like_selective_samples.append(dt_like)

                    t1 = time.perf_counter()
                    cands = fts_prefilter_ids(conn, db_file, q)
                    if cands is not None and len(cands) <= 2000:
                        if not cands:
                            fts_hits = []
                        else:
                            sids = sorted(cands)
                            fts_hits = conn.execute(
                                f"SELECT id FROM items WHERE id IN ({','.join('?' for _ in sids)}) AND (title LIKE ? OR url LIKE ? OR COALESCE(text,'') LIKE ?) ORDER BY id DESC LIMIT 50",
                                (*sids, pat, pat, pat),
                            ).fetchall()
                    else:
                        fts_hits = conn.execute(
                            "SELECT id FROM items WHERE (title LIKE ? OR url LIKE ? OR COALESCE(text,'') LIKE ?) ORDER BY id DESC LIMIT 50",
                            (pat, pat, pat),
                        ).fetchall()
                    dt_fts = (time.perf_counter() - t1) * 1000
                    fts_all_samples.append(dt_fts)
                    if is_selective:
                        fts_selective_samples.append(dt_fts)
                    assert [r[0] for r in like_hits] == [r[0] for r in fts_hits]

            # Warm vector cache once, record cold load vs warm query
            t_vec_cold = time.perf_counter()
            search_items(
                conn, db_file, query="超图对比学习信息茧房", mode="semantic", limit=20, decode_json_fn=lambda x: None
            )
            vec_cold_load_ms = round((time.perf_counter() - t_vec_cold) * 1000, 1)

            bm25_samples, sem_samples, hybrid_samples, sim_samples = [], [], [], []
            for _ in range(5):
                for q in queries:
                    t0 = time.perf_counter()
                    search_items(conn, db_file, query=q, mode="fts", limit=20, decode_json_fn=lambda x: None)
                    bm25_samples.append((time.perf_counter() - t0) * 1000)

                    t0 = time.perf_counter()
                    search_items(conn, db_file, query=q, mode="semantic", limit=20, decode_json_fn=lambda x: None)
                    sem_samples.append((time.perf_counter() - t0) * 1000)

                    t0 = time.perf_counter()
                    search_items(conn, db_file, query=q, mode="hybrid", limit=20, decode_json_fn=lambda x: None)
                    hybrid_samples.append((time.perf_counter() - t0) * 1000)

            for item_id in (17_421, 58_903, 89_112, 100, 50_000):
                for _ in range(4):
                    t0 = time.perf_counter()
                    find_related_items(conn, db_file, item_id=item_id, limit=5, decode_json_fn=lambda x: None)
                    sim_samples.append((time.perf_counter() - t0) * 1000)

            # Attention dashboard summary:
            # (a) Realistic 7-day slice (~3,500 visits = 500 pages/day) inside 150,000 historical visits
            # (b) Extreme stress window covering all 150,000 visits at once
            att_7d_samples = []
            att_150k_samples = []
            win_to = base_ts + num_visits * 3500
            win_from_realistic = win_to - 3_500 * 3500
            win_from_all = base_ts
            for _ in range(8):
                t0 = time.perf_counter()
                summary_7d = build_attention_summary(
                    conn, from_ts=win_from_realistic, to_ts=win_to, days=7, tz_offset_minutes=480
                )
                att_7d_samples.append((time.perf_counter() - t0) * 1000)
            for _ in range(4):
                t0 = time.perf_counter()
                summary = build_attention_summary(
                    conn, from_ts=win_from_all, to_ts=win_to, days=365, tz_offset_minutes=480
                )
                att_150k_samples.append((time.perf_counter() - t0) * 1000)

            selective_speedup_p50 = round(
                statistics.median(like_selective_samples) / max(0.001, statistics.median(fts_selective_samples)), 1
            )
            overall_speedup_p50 = round(
                statistics.median(like_all_samples) / max(0.001, statistics.median(fts_all_samples)), 1
            )
            return {
                "dataset": {
                    "items": num_items,
                    "embeddings": num_items,
                    "embedding_dim": EMBEDDING_DIM,
                    "page_visits": num_visits,
                    "seed_time_ms": t_seed_ms,
                    "fts5_initial_index_build_ms": fts_build_ms,
                    "vector_matrix_cold_load_ms": vec_cold_load_ms,
                    "primary_db_size_mib": round(db_file.stat().st_size / (1024 * 1024), 2),
                    "fts5_sidecar_size_mib": round(
                        (Path(str(db_file) + ".fts5").stat().st_size) / (1024 * 1024), 2
                    ),
                },
                "latencies": {
                    "legacy_like_selective_scan": _stats(like_selective_samples),
                    "fts5_prefiltered_selective_exact": _stats(fts_selective_samples),
                    "legacy_like_mixed_scan": _stats(like_all_samples),
                    "fts5_prefiltered_mixed_exact": _stats(fts_all_samples),
                    "fts5_bm25_ranked_search": _stats(bm25_samples),
                    "vector_100k_cosine_semantic_search": _stats(sem_samples),
                    "hybrid_rrf_search": _stats(hybrid_samples),
                    "related_items_100k_top5": _stats(sim_samples),
                    "attention_7d_slice_3500_visits": _stats(att_7d_samples),
                    "attention_365d_all_150k_visits": _stats(att_150k_samples),
                },
                "selective_exact_p50_speedup_x": selective_speedup_p50,
                "mixed_exact_p50_speedup_x": overall_speedup_p50,
                "attention_7d_slice_visits": summary_7d["totals"]["total_visits"],
                "sample_attention_window_visits": summary["totals"]["total_visits"],
            }
        finally:
            conn.close()
            remove_search_index(db_file)


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, ensure_ascii=False, indent=2))
