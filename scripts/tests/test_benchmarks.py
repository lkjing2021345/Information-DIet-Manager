"""Automated verification of the Golden Retrieval/Classification & Scale Benchmark Suite."""
from __future__ import annotations

from scripts.run_benchmarks import run_all_benchmarks


def test_golden_bilingual_retrieval_and_classification_benchmarks_exceed_baselines():
    report = run_all_benchmarks(scale_items=240, query_iterations=12)
    golden = report["golden"]
    ret = golden["retrieval"]

    # 1. Cross-lingual ZH<->EN recall on 64-concept 256-D embedder must dramatically beat FTS5 & chargram-v1
    assert ret["fts"]["cross_lingual_recall_at_5"] <= 0.15
    assert ret["chargram-v1"]["cross_lingual_recall_at_5"] <= 0.25
    assert ret["semantic"]["cross_lingual_recall_at_5"] >= 0.85
    assert ret["hybrid"]["cross_lingual_recall_at_5"] >= 0.85

    # 2. Hybrid RRF achieves top overall Recall@5 and MRR@10 across the full 24-query suite
    assert ret["hybrid"]["recall_at_5"] >= 0.90
    assert ret["hybrid"]["mrr_at_10"] >= 0.80
    assert ret["hybrid"]["recall_at_5"] > ret["fts"]["recall_at_5"]
    assert ret["hybrid"]["recall_at_5"] > ret["chargram-v1"]["recall_at_5"]

    # 3. 7-Category classification & bilingual sentiment Macro-F1
    assert golden["classification"]["macro_f1"] >= 0.82
    assert golden["sentiment"]["macro_f1"] >= 0.80

    # 4. Scale & latency harness produces valid monotonic percentiles and cleans up temp DB
    scale = report["scale"]
    assert scale["items"] == 240
    assert scale["visits"] == 960
    for op in ("cursor_page_50", "fts5_bm25", "semantic_256d", "hybrid_rrf"):
        lat = scale["latencies_ms"][op]
        assert 0.0 < lat["p50"] <= lat["p95"] <= lat["p99"] < 250.0
