from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import sys
import time
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from . import db, export_io
from .analysis_json import InvalidStoredAnalysis, load_analysis_json, validate_analysis_value
from .attention_metrics import (
    build_attention_summary,
    enrich_items_with_attention,
    record_visit_by_url,
    upsert_page_visit,
)
from .data_management import install_data_routes
from .db import get_conn, init_db
from .full_analysis_contract import valid_full_analysis_cache
from .global_statistics_contract import valid_global_statistics_cache
from .ingestion_parsers import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    MAX_TEXT_LEN,
    _WORD_RE,
    _as_json,
    _clean_import_str,
    _clean_optional_str,
    _coerce_int,
    _embedding_input_text,
    _hashed_chargram_embedding,
    _load_items_from_csv,
    _load_items_from_json,
    _load_items_from_jsonl,
    _parse_meta,
    _parse_tags,
    _prepare_item,
    _read_upload,
    _truncate_text,
    _vector_to_blob,
)
from .cognitive_metabolism import (
    compute_cognitive_metabolism,
    get_active_diet_mode,
    set_active_diet_mode,
)
from .item_pagination import read_cursor_page
from .local_analysis_pipeline import execute_local_lightweight_pipeline
from .local_inference import (
    active_embedding_spec,
    active_onnx_analysis_signature,
    embed_texts,
    get_inference_status,
)
from .llm_nutrition import (
    NutritionConfigError,
    NutritionInferenceError,
    analyze_batch_nutrition,
    analyze_single_item_nutrition,
    close_nutrition_sidecar,
    enrich_items_with_nutrition,
    get_public_llm_config,
    save_llm_config,
)
from .models import (
    DesktopExchangePayload,
    DietModePayload,
    FeedTelemetryAck,
    FeedTelemetryRequest,
    IngestAck,
    IngestItem,
    IngestRequest,
    ItemCurationPayload,
    MAX_INGEST_TS,
    NutritionBatchPayload,
    NutritionConfigPayload,
    PairingClaimPayload,
    PairingRequestPayload,
    VisitTelemetryAck,
    VisitTelemetryRequest,
)
from .owned_work import WorkOwner, run_owned_sync
from .pairing import GLOBAL_PAIRING
from .search_engine import (
    close_search_sidecar,
    find_related_items,
    fts_prefilter_ids,
    invalidate_vector_cache,
    search_items,
)
from .security import LocalAccessMiddleware, LocalSecurity, process_ownership
from .static_ui import desktop_mode_enabled, serve_ui_asset
from .taste_curation import (
    CurationValidationError,
    close_curation_sidecar,
    curation_category_signature,
    enrich_items_with_curation,
    get_all_curated_categories,
    get_curated_category_map,
    record_feed_session,
    upsert_item_curation,
)
from .training_export import (
    EXPORT_CSV_COLUMNS,
    TRAINING_CSV_COLUMNS,
    _compress_ws,
    _host_is_private,
    _is_auth_like,
    _is_internal_url,
    _is_search_like,
    prepare_training_rows as _prepare_training_rows,
    shape_export_rows as _shape_export_rows,
)
from .utils import normalize_text, normalize_url, sanitize_ingest_url, sha256_hex
from .visualization_cache import (
    _cache_count,
    format_timezone_label as _format_timezone_label,
    valid_visualization_cache as _check_visualization_cache,
    valid_visualization_series as _valid_visualization_series,
)
from .visualization_metrics import finite_metric
JOB_QUEUED = "queued"
JOB_RUNNING = "running"
JOB_COMPLETED = "completed"
JOB_FAILED = "failed"
MAX_ANALYSIS_JOB_HISTORY = 500
MAX_ANALYSIS_RUN_HISTORY = 365
EXPERIMENTAL_ANALYSIS_NOTICE = (
    "Experimental legacy analysis only; not a health, psychological, personality, or diagnostic assessment."
)
DEFAULT_VIS_DAYS = 7
MIN_VIS_RECORDS = 5
DEFAULT_REPEAT_THRESHOLD = 0.85
CATEGORY_ALIAS_MAP = {
    "entertainment": "ent",
    "learning": "edu",
    "news": "news",
    "social": "soc",
    "shopping": "shopping",
    "tools": "tools",
    "other": "other",
}
CHANNEL_CANONICAL_KEYS = ("ent", "edu", "news", "soc", "other")
CHANNEL_ALIAS_MAP = {
    "ent": "ent",
    "edu": "edu",
    "news": "news",
    "soc": "soc",
    "other": "other",
    "entertainment": "ent",
    "learning": "edu",
    "social": "soc",
    "娱乐": "ent",
    "学习": "edu",
    "新闻": "news",
    "社交": "soc",
}


def _now_ms() -> int:
    return int(time.time() * 1000)


def _schema_path() -> Path:
    return Path(__file__).resolve().parent / "schema.sql"


def _row_from_item(item: IngestItem, *, preserve_text: bool = False) -> Dict[str, Any]:
    title = (item.title or "").strip()
    # Versioned backups already passed their schema/checksum checks. Preserve
    # their text exactly; new collection/import retains its normal text policy.
    text = item.text
    if not preserve_text:
        text = _clean_optional_str(text)
        if text is None:
            text = title
        text = _truncate_text(text)
    stored_url = sanitize_ingest_url(str(item.url))
    url_norm = normalize_url(stored_url)
    content_norm = normalize_text(title, text)
    return {
        "url": stored_url,
        "title": title,
        "text": text,
        "ts": item.ts,
        "source": item.source,
        "lang": item.lang,
        "channel": item.channel,
        "author": item.author,
        "tags": _as_json(item.tags),
        "meta": _as_json(item.meta),
        "url_hash": sha256_hex(url_norm),
        "content_hash": sha256_hex(content_norm),
        "created_at": _now_ms(),
    }


def _upsert_embedding(
    conn: Any, item_id: int, title: Optional[str], text: Optional[str]
) -> None:
    input_text = _embedding_input_text(title, text)
    vectors, model_id, dim = embed_texts([input_text], db_path=db.DB_PATH)
    vector = vectors[0]
    conn.execute(
        """
        INSERT INTO embeddings (item_id, vector, vector_path, model, dim, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id) DO UPDATE SET
            vector=excluded.vector,
            vector_path=excluded.vector_path,
            model=excluded.model,
            dim=excluded.dim,
            created_at=excluded.created_at
        """,
        (
            item_id,
            _vector_to_blob(vector),
            None,
            model_id,
            dim,
            _now_ms(),
        ),
    )


_DEFAULT_UPSERT_EMBEDDING = _upsert_embedding


def _upsert_embeddings_batch(
    conn: Any, batch_rows: List[Tuple[int, Optional[str], Optional[str]]]
) -> None:
    if not batch_rows:
        return
    now_ms = _now_ms()
    step = 128
    for start in range(0, len(batch_rows), step):
        chunk = batch_rows[start : start + step]
        inputs = [_embedding_input_text(title, text) for _id, title, text in chunk]
        vectors, model_id, dim = embed_texts(inputs, db_path=db.DB_PATH)
        params = [
            (item_id, _vector_to_blob(vec), None, model_id, dim, now_ms)
            for (item_id, _t, _b), vec in zip(chunk, vectors)
        ]
        conn.executemany(
            """
            INSERT INTO embeddings (item_id, vector, vector_path, model, dim, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(item_id) DO UPDATE SET
                vector=excluded.vector,
                vector_path=excluded.vector_path,
                model=excluded.model,
                dim=excluded.dim,
                created_at=excluded.created_at
            """,
            params,
        )


def _backfill_missing_embeddings(conn: Any, limit: int = 2000) -> int:
    rows = conn.execute(
        """
        SELECT i.id, i.title, i.text
        FROM items AS i
        LEFT JOIN embeddings AS e ON e.item_id = i.id
        WHERE e.item_id IS NULL
        ORDER BY i.id ASC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    count = 0
    for row in rows:
        _upsert_embedding(conn, int(row["id"]), row["title"], row["text"])
        count += 1
    return count


def _item_dataset_state(conn: Any) -> Dict[str, Any]:
    """Read inside the caller's transaction; timestamps alone miss same-ms inserts."""
    state = dict(conn.execute(
        "SELECT COUNT(*) AS total_count, COALESCE(MAX(id), 0) AS max_id, "
        "COALESCE(MAX(created_at), 0) AS max_created_at FROM items"
    ).fetchone())
    state.update(dict(conn.execute(
        "SELECT database_id, revision FROM items_revision WHERE singleton = 1"
    ).fetchone()))
    return state


def _stable_hash_payload(data: Dict[str, Any]) -> str:
    payload = json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return sha256_hex(payload)


def _lsj_algorithms_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "lsj" / "src" / "algorithms"


def _ensure_lsj_import_path() -> None:
    alg_dir = _lsj_algorithms_dir()
    path = str(alg_dir)
    if path not in sys.path:
        sys.path.insert(0, path)


def _normalize_category_key(value: Any) -> str:
    return str(value or "other").strip().lower() or "other"


def _canonicalize_channel_key(value: Any) -> str:
    key = _clean_optional_str(value) or "other"
    return CHANNEL_ALIAS_MAP.get(key.lower(), "other")


def _normalize_channel_counts(counts: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    if counts is None:
        return None

    normalized: Dict[str, int] = {}
    for raw_key, raw_count in counts.items():
        canonical_key = _canonicalize_channel_key(raw_key)
        try:
            count = int(raw_count or 0)
        except (TypeError, ValueError):
            continue
        normalized[canonical_key] = normalized.get(canonical_key, 0) + count

    return {key: normalized.get(key, 0) for key in CHANNEL_CANONICAL_KEYS}


def _default_visualization_payload() -> Dict[str, Any]:
    return {
        "time_series": [],
        "category_distribution": {},
        "sentiment_distribution": {},
        "similarity_histogram": {},
        "hourly_distribution": {},
    }


def _default_visualization_result(
    *,
    from_ts: Optional[int],
    to_ts: Optional[int],
    limit_rows: int,
    input_count: int = 0,
    generated_at: Optional[int] = None,
    pipeline_warning: Optional[str] = None,
    tz_offset_minutes: Optional[int] = None,
) -> Dict[str, Any]:
    aliases = {
        key: alias for key, alias in sorted(CATEGORY_ALIAS_MAP.items(), key=lambda item: item[0])
    }
    return {
        "window": {
            "from_ts": from_ts,
            "to_ts": to_ts,
            "limit_rows": limit_rows,
            "input_count": input_count,
        },
        "global": _default_visualization_payload(),
        "categories": {},
        "category_aliases": aliases,
        "category_counts": {},
        "analysis_status": "not_computed",
        "minimum_records": MIN_VIS_RECORDS,
        "date_timezone": _format_timezone_label(tz_offset_minutes),
        "pipeline_warning": pipeline_warning,
        "generated_at": generated_at if generated_at is not None else _now_ms(),
    }


def _prepare_analysis_dataframe(rows: List[Dict[str, Any]]) -> Any:
    import pandas as pd  # type: ignore

    df = pd.DataFrame(rows)
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna(df["title"]).astype(str)
    df["analysis_text"] = df["text"].where(
        df["text"].str.strip() != "", df["title"]
    )
    df["url"] = df["url"].fillna("").astype(str)
    df["channel"] = df["channel"].fillna("unknown").astype(str)
    return df


def _execute_lsj_pipeline(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"ok": True, "input_count": 0}

    try:
        _ensure_lsj_import_path()
        try:
            from classifier import ContentClassifier  # type: ignore
            from evaluator import InformationQualityEvaluator  # type: ignore
            from sentiment import SentimentAnalyzer  # type: ignore
            from similarity import SimilarityAnalyzer  # type: ignore
        except ImportError:
            return execute_local_lightweight_pipeline(rows, db_path=db.DB_PATH)

        df = _prepare_analysis_dataframe(rows)

        classifier_model = (os.environ.get("IDM_CLASSIFIER_MODEL_PATH") or "").strip() or None
        sentiment_model = (os.environ.get("IDM_SENTIMENT_MODEL_PATH") or "").strip() or None

        classifier = ContentClassifier(model_path=None)
        if classifier_model and classifier.load_model(classifier_model) is not True:
            raise RuntimeError("Configured classifier model could not be loaded")

        sentiment = SentimentAnalyzer()
        if sentiment_model and sentiment.load_model(sentiment_model) is not True:
            raise RuntimeError("Configured sentiment model could not be loaded")
        similarity = SimilarityAnalyzer()
        evaluator = InformationQualityEvaluator(
            sentiment_analyzer=sentiment,
            content_classifier=classifier,
            similarity_analyzer=similarity,
        )

        df1 = classifier.batch_predict(
            df[["id", "title", "url", "analysis_text", "channel", "ts"]].copy()
        )
        curated_cat_map = get_curated_category_map(
            db.DB_PATH, [int(r["id"]) for r in rows if r.get("id") is not None]
        )
        if curated_cat_map and "id" in df1.columns and "category" in df1.columns:
            df1["category"] = [
                curated_cat_map.get(int(rid), orig)
                for rid, orig in zip(df1["id"].tolist(), df1["category"].tolist())
            ]
        df2 = sentiment.batch_predict(
            df1, text_column="analysis_text", include_emotions=False, batch_size=500
        )
        df3 = similarity.batch_calculate_similarity(df2, text_column="analysis_text")
        if "similarity" not in df3.columns and "similarity_to_previous" in df3.columns:
            df3["similarity"] = df3["similarity_to_previous"]

        return {
            "ok": True,
            "input_count": int(len(df3)),
            "evaluator": evaluator,
            "df3": df3,
        }
    except Exception:
        # Model exceptions can contain source text or private filesystem paths.
        # Do not expose/persist them or replace failed inference with hash scores.
        return {
            "ok": False,
            "input_count": len(rows),
            "warning": "Experimental analysis is unavailable; check the local analysis dependencies and configuration.",
        }


def _build_visualization_result(
    rows: List[Dict[str, Any]],
    *,
    from_ts: Optional[int],
    to_ts: Optional[int],
    limit_rows: int,
    tz_offset_minutes: Optional[int] = None,
) -> Dict[str, Any]:
    resolved_offset = 0 if tz_offset_minutes is None else int(tz_offset_minutes)
    base = _default_visualization_result(
        from_ts=from_ts,
        to_ts=to_ts,
        limit_rows=limit_rows,
        input_count=len(rows),
        tz_offset_minutes=resolved_offset,
    )
    if not rows:
        base["analysis_status"] = "empty"
        return base
    if len(rows) < MIN_VIS_RECORDS:
        base["analysis_status"] = "insufficient_data"
        return base
    execution = _execute_lsj_pipeline(rows)

    if not execution.get("ok"):
        base["analysis_status"] = "unavailable"
        base["pipeline_warning"] = execution.get("warning")
        return base

    try:
        from .visualization_metrics import build_visualization_metrics

        df3 = execution["df3"]
        # Adjacent-pair results only describe the original (ts, id) sequence.
        # A pipeline that drops or reorders rows must not silently relabel them.
        if (len(df3) != len(rows) or df3["id"].tolist() != [r["id"] for r in rows]
                or df3["ts"].tolist() != [r["ts"] for r in rows]):
            raise ValueError("Pipeline record alignment changed")
        metrics = build_visualization_metrics(
            df3, repeat_threshold=DEFAULT_REPEAT_THRESHOLD,
            category_aliases=CATEGORY_ALIAS_MAP, tz_offset_minutes=resolved_offset,
        )
    except Exception:
        # Do not turn a failed metric computation into zeroes or a successful chart.
        base["analysis_status"] = "failed"
        base["pipeline_warning"] = "visualization computation failed"
        return base

    base["window"]["processed_count"] = metrics["processed_count"]
    base["analysis_status"] = "ready"
    base["global"] = metrics["global"]
    base["categories"] = metrics["categories"]
    base["category_counts"] = metrics["category_counts"]
    base["coverage"] = metrics["coverage"]
    return base


def _load_items_for_analysis(
    conn: Any,
    from_ts: Optional[int],
    to_ts: Optional[int],
    limit_rows: int,
) -> List[Dict[str, Any]]:
    where_parts = ["1=1"]
    params: List[Any] = []
    if from_ts is not None:
        where_parts.append("ts >= ?")
        params.append(from_ts)
    if to_ts is not None:
        where_parts.append("ts <= ?")
        params.append(to_ts)
    where_sql = " AND ".join(where_parts)
    sql = f"""
        SELECT id, url, title, text, ts, channel, created_at
        FROM items
        WHERE {where_sql}
        ORDER BY ts ASC, id ASC
        LIMIT ?
    """
    params.append(limit_rows)
    rows = conn.execute(sql, tuple(params)).fetchall()
    return [dict(r) for r in rows]


def _insert_analysis_job(
    conn: Any,
    *,
    status: str,
    input_hash: str,
    day: str,
    from_ts: Optional[int],
    to_ts: Optional[int],
    limit_rows: int,
    item_max_created_at: int,
    input_count: int,
    cache_hit: bool,
) -> int:
    now_ms = _now_ms()
    cur = conn.execute(
        """
        INSERT INTO analysis_jobs (
            status, input_hash, day, from_ts, to_ts, limit_rows, item_max_created_at,
            input_count, cache_hit, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            status,
            input_hash,
            day,
            from_ts,
            to_ts,
            limit_rows,
            item_max_created_at,
            input_count,
            1 if cache_hit else 0,
            now_ms,
            now_ms,
        ),
    )
    return int(cur.lastrowid)


def _prune_analysis_history(conn: Any) -> None:
    """Keep terminal analysis history bounded without touching active work.

    Jobs are also used as a best-effort cache.  Retaining the newest terminal
    rows keeps recent cache reuse intact while allowing older keys to be
    recomputed instead of letting payloads grow the per-user database forever.
    The latest run rows are retained for the history endpoint; destructive
    data operations still clear all derived state through ``clear_derived``.
    """
    conn.execute(
        """
        DELETE FROM analysis_jobs
        WHERE status IN (?, ?)
          AND id NOT IN (
              SELECT id
              FROM analysis_jobs
              WHERE status IN (?, ?)
              ORDER BY id DESC
              LIMIT ?
          )
        """,
        (JOB_COMPLETED, JOB_FAILED, JOB_COMPLETED, JOB_FAILED,
         max(1, int(MAX_ANALYSIS_JOB_HISTORY))),
    )
    conn.execute(
        """
        DELETE FROM analysis_runs
        WHERE id NOT IN (
            SELECT id
            FROM analysis_runs
            ORDER BY id DESC
            LIMIT ?
        )
        """,
        (max(1, int(MAX_ANALYSIS_RUN_HISTORY)),),
    )


def _update_analysis_job(
    conn: Any,
    job_id: int,
    *,
    status: str,
    error: Optional[str] = None,
    result_payload: Optional[Dict[str, Any]] = None,
    metrics_json: Optional[Dict[str, Any]] = None,
    duration_ms: Optional[int] = None,
    started_at: Optional[int] = None,
    finished_at: Optional[int] = None,
) -> None:
    now_ms = _now_ms()
    conn.execute(
        """
        UPDATE analysis_jobs
        SET status = ?,
            error = ?,
            result_payload = COALESCE(?, result_payload),
            metrics_json = COALESCE(?, metrics_json),
            duration_ms = COALESCE(?, duration_ms),
            started_at = COALESCE(?, started_at),
            finished_at = COALESCE(?, finished_at),
            updated_at = ?
        WHERE id = ?
        """,
        (
            status,
            error,
            _as_json(result_payload) if result_payload is not None else None,
            _as_json(metrics_json) if metrics_json is not None else None,
            duration_ms,
            started_at,
            finished_at,
            now_ms,
            job_id,
        ),
    )
    if status in {JOB_COMPLETED, JOB_FAILED}:
        _prune_analysis_history(conn)


def _recover_interrupted_analysis_jobs() -> None:
    """Called only during startup while this process owns the database lock."""
    recovered_at = _now_ms()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            UPDATE analysis_jobs
            SET status = ?, error = ?, finished_at = ?, updated_at = ?
            WHERE status IN (?, ?)
            """,
            (JOB_FAILED, "Analysis was interrupted before this service start; run it again.",
             recovered_at, recovered_at, JOB_QUEUED, JOB_RUNNING),
        )
        _prune_analysis_history(conn)


class AnalysisUnavailableError(RuntimeError):
    """Expected optional-inference failure; never carries raw model exceptions."""


def _run_lsj_pipeline(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "input_count": 0,
            "category_counts": {},
            "sentiment_counts": {},
            "comparison_count": 0,
            "sentiment_count": 0,
            "polarity_count": 0,
            "negative_ratio": None,
            "avg_sentiment": None,
            "repeat_ratio": None,
            "quick_evaluation": None,
            "full_report": None,
        }

    execution = _execute_lsj_pipeline(rows)
    if not execution.get("ok"):
        raise AnalysisUnavailableError("Experimental analysis is unavailable.")

    df3 = execution["df3"]
    # Scores and adjacent comparisons must describe the original input sequence.
    # Broken adapter output is an internal failure, not incomplete measurements.
    try:
        aligned = (type(execution.get("input_count")) is int
                   and execution["input_count"] == len(rows) and len(df3) == len(rows)
                   and df3["id"].tolist() == [row["id"] for row in rows]
                   and df3["ts"].tolist() == [row["ts"] for row in rows])
    except Exception:
        aligned = False
    if not aligned:
        raise RuntimeError("Pipeline record alignment changed")
    evaluator = execution["evaluator"]
    quick = evaluator.quick_evaluate(df3)
    report = evaluator.evaluate(df3, detailed=False).to_dict()

    category_norm = df3["category"].fillna("other").astype(str)
    similarities: List[float] = []
    polarities: List[float] = []
    sentiment_counts: Dict[str, int] = {}
    for index, row in enumerate(df3.to_dict("records")):
        similarity = finite_metric(row.get("similarity"), 0, 1)
        if (index > 0 and similarity is not None
                and ("similarity_valid" not in row or row["similarity_valid"] is True)):
            similarities.append(similarity)
        sentiment = row.get("sentiment")
        label = sentiment.strip().lower() if isinstance(sentiment, str) else None
        if (label not in {"positive", "neutral", "negative"}
                or ("sentiment_valid" in row and row["sentiment_valid"] is not True)):
            continue
        # Only the metric with missing measurements loses observations; category
        # counts above retain the complete input, including the first record.
        key = label.title()
        sentiment_counts[key] = sentiment_counts.get(key, 0) + 1
        polarity = finite_metric(row.get("polarity"), -1, 1)
        if polarity is not None:
            polarities.append(polarity)
    sentiment_count = sum(sentiment_counts.values())
    negative_ratio = sentiment_counts.get("Negative", 0) / sentiment_count if sentiment_count else None
    avg_sentiment = math.fsum(polarities) / len(polarities) if polarities else None
    repeat_ratio = (sum(value >= DEFAULT_REPEAT_THRESHOLD for value in similarities) / len(similarities)
                    if similarities else None)

    category_counts = {
        str(k): int(v) for k, v in category_norm.value_counts().to_dict().items()
    }
    return {
        "input_count": len(rows),
        "category_counts": category_counts,
        "sentiment_counts": sentiment_counts,
        "comparison_count": len(similarities),
        "sentiment_count": sentiment_count,
        "polarity_count": len(polarities),
        "negative_ratio": negative_ratio,
        "avg_sentiment": avg_sentiment,
        "repeat_ratio": repeat_ratio,
        "quick_evaluation": quick,
        "full_report": report,
        "pipeline_warning": None,
    }


def _get_job_row(conn: Any, job_id: int) -> Optional[Dict[str, Any]]:
    # Python integers are unbounded, but SQLite INTEGER primary keys are not.
    # An unrepresentable identifier cannot name a stored job.
    if not -(2**63) <= job_id <= 2**63 - 1:
        return None
    row = conn.execute(
        "SELECT * FROM analysis_jobs WHERE id = ? LIMIT 1",
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    data = dict(row)
    _validate_stored_analysis(data)
    for key in ("result_payload", "metrics_json"):
        data[key] = _read_stored_analysis(data.get(key))
    data["cache_hit"] = bool(data.get("cache_hit", 0))
    return data


def insert_items(items: Iterable[IngestItem], *, connection=None, preserve_text: bool = False) -> Tuple[int, int]:
    inserted = 0
    duplicates = 0
    sql = """
        INSERT INTO items (
            url, title, text, ts, source, lang, channel, author, tags, meta,
            url_hash, content_hash, created_at
        ) VALUES (
            :url, :title, :text, :ts, :source, :lang, :channel, :author, :tags, :meta,
            :url_hash, :content_hash, :created_at
        ) ON CONFLICT(url_hash) DO NOTHING
    """
    with (get_conn() if connection is None else nullcontext(connection)) as conn:
        if connection is None:
            conn.execute("BEGIN IMMEDIATE")
        pending_embeddings: List[Tuple[int, Optional[str], Optional[str]]] = []
        use_batch_embed = _upsert_embedding is _DEFAULT_UPSERT_EMBEDDING
        for item in items:
            row = _row_from_item(item, preserve_text=True) if preserve_text else _row_from_item(item)
            cur = conn.execute(sql, row)
            if cur.rowcount == 1:
                inserted += 1
                item_id = int(cur.lastrowid)
                if use_batch_embed:
                    pending_embeddings.append((item_id, row.get("title"), row.get("text")))
                else:
                    _upsert_embedding(
                        conn, item_id, row.get("title"), row.get("text")
                    )
            else:
                duplicates += 1
                existing = conn.execute(
                    "SELECT id FROM items WHERE url_hash = ? LIMIT 1",
                    (row["url_hash"],),
                ).fetchone()
                item_id = int(existing["id"]) if existing is not None else 0
            if not preserve_text and item_id > 0:
                upsert_page_visit(
                    conn,
                    item_id=item_id,
                    visited_at=int(row["ts"]),
                    active_dwell_ms=0,
                    source=str(row["source"]),
                    now_ms=int(row["created_at"]),
                )
        if pending_embeddings:
            _upsert_embeddings_batch(conn, pending_embeddings)
    return inserted, duplicates


# 以下函数用于辅助“后端->逻辑”的接口实现
def _stored_analysis_conflict() -> HTTPException:
    return HTTPException(status_code=409, detail={
        "code": "stored_analysis_invalid", "message": "Stored analysis data is invalid.",
    })


def _validate_stored_analysis(value: Any) -> None:
    try:
        validate_analysis_value(value)
    except InvalidStoredAnalysis:
        raise _stored_analysis_conflict() from None


def _read_stored_analysis(value: Any) -> Any:
    try:
        return load_analysis_json(value)
    except InvalidStoredAnalysis:
        raise _stored_analysis_conflict() from None


def _load_analysis_cache(value: Any) -> Dict[str, Any]:
    """Invalid stored caches are recomputed; their historical rows stay intact."""
    try:
        payload = load_analysis_json(value)
        return payload if isinstance(payload, dict) else {}
    except InvalidStoredAnalysis:
        return {}


def _valid_visualization_cache(
    payload: Dict[str, Any], *, from_ts: int, to_ts: int, limit_rows: int,
    input_count: int, available_count: int, tz_offset_minutes: Optional[int] = None,
) -> bool:
    return _check_visualization_cache(
        payload,
        from_ts=from_ts,
        to_ts=to_ts,
        limit_rows=limit_rows,
        input_count=input_count,
        available_count=available_count,
        tz_offset_minutes=tz_offset_minutes,
        min_vis_records=MIN_VIS_RECORDS,
        max_ingest_ts=MAX_INGEST_TS,
        category_alias_map=CATEGORY_ALIAS_MAP,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    with process_ownership(db.DB_PATH):
        _app.state.security = LocalSecurity.load(db.DB_PATH)
        _app.state.operation_lock = asyncio.Lock()
        _app.state.analysis_lock = asyncio.Lock()
        _app.state.request_slots = asyncio.Semaphore(4)
        _app.state.export_slots = asyncio.Semaphore(2)
        work_owner = WorkOwner()
        _app.state.work_owner = work_owner
        init_db(_schema_path())
        _recover_interrupted_analysis_jobs()
        try:
            yield
        finally:
            # Uvicorn may end lifespan immediately after cancelling requests.
            # Retain the OS database lock until their actual workers finish.
            await work_owner.drain()
            close_search_sidecar(db.DB_PATH)
            close_nutrition_sidecar(db.DB_PATH)
            close_curation_sidecar(db.DB_PATH)


app = FastAPI(
    title="Information Diet Manager (MVP)",
    lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None,
)

@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request, exc: RequestValidationError):
    # Do not echo page text, invalid JSON values or exception contexts from a request.
    details = [{"type": error["type"], "loc": error["loc"], "msg": error["msg"]}
               for error in exc.errors()]
    return Response(json.dumps({"detail": details}, ensure_ascii=True),
                    status_code=422, media_type="application/json")


app.add_middleware(LocalAccessMiddleware)
install_data_routes(app, insert_items)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/session")
def session(request: Request):
    return {"role": request.scope["idm_role"]}


def _collect_sync(item: IngestItem) -> IngestAck:
    inserted, duplicates = insert_items([item])
    return IngestAck(inserted=inserted, duplicates=duplicates, failed=0)


def _collect_batch_sync(payload: IngestRequest) -> IngestAck:
    inserted, duplicates = insert_items(payload.items)
    return IngestAck(inserted=inserted, duplicates=duplicates, failed=0)


@app.post("/collect", response_model=IngestAck)
async def collect(item: IngestItem) -> IngestAck:
    return await run_owned_sync(_collect_sync, item=item)


@app.post("/collect/batch", response_model=IngestAck)
async def collect_batch(payload: IngestRequest) -> IngestAck:
    return await run_owned_sync(_collect_batch_sync, payload=payload)


def _collect_visit_sync(payload: VisitTelemetryRequest) -> VisitTelemetryAck:
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        return record_visit_by_url(conn, payload, now_ms=_now_ms())


@app.post("/collect/visit", response_model=VisitTelemetryAck)
async def collect_visit(payload: VisitTelemetryRequest) -> VisitTelemetryAck:
    return await run_owned_sync(_collect_visit_sync, payload=payload)


def _collect_feed_sync(payload: FeedTelemetryRequest) -> FeedTelemetryAck:
    try:
        res = record_feed_session(
            db.DB_PATH,
            url_or_host=str(payload.url),
            channel=payload.channel,
            started_at=payload.started_at,
            active_dwell_ms=payload.active_dwell_ms,
            scroll_bursts=payload.scroll_bursts,
            now_ms=_now_ms(),
        )
    except CurationValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return FeedTelemetryAck(recorded=int(res["recorded"]), host=str(res["host"]))


@app.post("/collect/feed", response_model=FeedTelemetryAck)
async def collect_feed(payload: FeedTelemetryRequest) -> FeedTelemetryAck:
    return await run_owned_sync(_collect_feed_sync, payload=payload)


@app.post("/import", response_model=IngestAck)
async def import_items(file: UploadFile = File(...)) -> IngestAck:
    # Keep FastAPI's request-owned upload open until its worker stops reading.
    return await run_owned_sync(_import_items_sync, file=file)


def _import_items_sync(file: UploadFile) -> IngestAck:
    filename = (file.filename or "").lower()
    text = _read_upload(file)
    failed = 0
    raw_items: List[Dict[str, Any]] = []
    try:
        if filename.endswith(".csv"):
            raw_items = _load_items_from_csv(text)
        elif filename.endswith(".jsonl"):
            raw_items = _load_items_from_jsonl(text)
        elif filename.endswith(".json"):
            raw_items = _load_items_from_json(text)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type.")
    except (ValueError, csv.Error, RecursionError):
        raise HTTPException(
            status_code=400, detail="Invalid file contents."
        ) from None
    items: List[IngestItem] = []
    for raw in raw_items:
        try:
            items.append(_prepare_item(raw))
        except Exception:
            failed += 1
    inserted, duplicates = insert_items(items)
    return IngestAck(inserted=inserted, duplicates=duplicates, failed=failed)


def _read_stored_item_json(value: Any) -> Any:
    """Apply shared JSON safety checks without imposing ingest-field shapes."""
    try:
        return load_analysis_json(value)
    except InvalidStoredAnalysis:
        raise HTTPException(409, detail={
            "code": "stored_item_invalid", "message": "Stored item JSON is invalid.",
        }) from None


def _validate_filter_text(value: Optional[str], label: str) -> Optional[str]:
    if value is None:
        return None
    if any(0xD800 <= ord(ch) <= 0xDFFF or ch == "\x00" for ch in value):
        raise HTTPException(400, detail=f"Invalid {label} parameter.")
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(400, detail=f"{label} cannot be blank.")
    return cleaned


def _build_items_filter(
    *,
    conn: Optional[Any] = None,
    q: Optional[str],
    source: Optional[str],
    channel: Optional[str],
    from_ts: Optional[int],
    to_ts: Optional[int],
) -> Tuple[str, Tuple[Any, ...], Optional[str]]:
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(400, detail="from_ts cannot be greater than to_ts")
    q_clean = _validate_filter_text(q, "q")
    channel_clean = _validate_filter_text(channel, "channel")
    if channel_clean is not None:
        channel_clean = channel_clean.lower()

    clauses: List[str] = ["1=1"]
    params: List[Any] = []
    active: Dict[str, Any] = {}

    if q_clean is not None:
        if conn is not None:
            candidate_ids = fts_prefilter_ids(conn, db.DB_PATH, q_clean)
            if candidate_ids is not None:
                if not candidate_ids:
                    clauses.append("1=0")
                elif len(candidate_ids) <= 2000:
                    sorted_ids = sorted(candidate_ids)
                    clauses.append(f"id IN ({','.join('?' for _ in sorted_ids)})")
                    params.extend(sorted_ids)
        escaped = q_clean.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like_pattern = f"%{escaped}%"
        clauses.append("(title LIKE ? ESCAPE '\\' OR url LIKE ? ESCAPE '\\' OR COALESCE(text, '') LIKE ? ESCAPE '\\')")
        params.extend((like_pattern, like_pattern, like_pattern))
        active["q"] = q_clean
    if source is not None:
        clauses.append("source = ?")
        params.append(source)
        active["source"] = source
    if channel_clean is not None:
        clauses.append("LOWER(TRIM(COALESCE(channel, ''))) = ?")
        params.append(channel_clean)
        active["channel"] = channel_clean
    if from_ts is not None:
        clauses.append("ts >= ?")
        params.append(from_ts)
        active["from_ts"] = from_ts
    if to_ts is not None:
        clauses.append("ts <= ?")
        params.append(to_ts)
        active["to_ts"] = to_ts

    filter_hash = _stable_hash_payload(active) if active else None
    return " AND ".join(clauses), tuple(params), filter_hash


@app.get("/items")
def list_items(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    limit: Optional[int] = Query(None, ge=1, le=200),
    pagination: str = Query("offset", pattern="^(offset|cursor)$"),
    cursor: Optional[str] = Query(None, min_length=1, max_length=2048),
    q: Optional[str] = Query(None, min_length=1, max_length=200),
    source: Optional[str] = Query(None, pattern="^(plugin|import)$"),
    channel: Optional[str] = Query(None, min_length=1, max_length=32),
    from_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    to_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    include_attention: bool = Query(False),
    include_nutrition: bool = Query(False),
    include_curation: bool = Query(False),
) -> Dict[str, Any]:
    if cursor is not None and pagination != "cursor":
        raise HTTPException(400, detail="A cursor requires pagination=cursor.")
    if pagination == "cursor" and (page != 1 or limit is not None):
        raise HTTPException(400, detail="Cursor pagination uses page_size and cursor only.")
    # Validate filter syntax before entering SQLite.
    _build_items_filter(q=q, source=source, channel=channel, from_ts=from_ts, to_ts=to_ts)
    if limit is not None:
        page_size = limit
    offset = (page - 1) * page_size
    attention_by_id: Dict[int, Dict[str, Any]] = {}
    nutrition_by_id: Dict[int, Dict[str, Any]] = {}
    curation_by_id: Dict[int, Dict[str, Any]] = {}
    with get_conn() as conn:
        conn.execute("BEGIN")
        where_sql, where_params, filter_hash = _build_items_filter(
            conn=conn, q=q, source=source, channel=channel, from_ts=from_ts, to_ts=to_ts,
        )
        if pagination == "cursor":
            rows, metadata = read_cursor_page(
                conn, page_size=page_size, cursor=cursor,
                where_sql=where_sql, where_params=where_params, filter_hash=filter_hash,
            )
        else:
            # Legacy page-number clients retain their contract, but each count
            # and page now share a SQLite snapshot within this request.
            total = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM items WHERE {where_sql}", where_params
            ).fetchone()["cnt"]
            rows = conn.execute(
                f"SELECT * FROM items WHERE {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
                (*where_params, page_size, min(offset, 2**63 - 1)),
            ).fetchall()
            metadata = {"page": page, "page_size": page_size, "total": total}
        if include_attention and rows:
            attention_by_id = enrich_items_with_attention(conn, [int(r["id"]) for r in rows])
    if include_nutrition and rows:
        nutrition_by_id = enrich_items_with_nutrition(db.DB_PATH, [int(r["id"]) for r in rows])
    if include_curation and rows:
        curation_by_id = enrich_items_with_curation(db.DB_PATH, [int(r["id"]) for r in rows])
    items: List[Dict[str, Any]] = []
    for row in rows:
        item: Dict[str, Any] = dict(row)
        for field in ("tags", "meta"):
            item[field] = _read_stored_item_json(item.get(field))
        if include_attention:
            item["attention"] = attention_by_id.get(
                int(item["id"]),
                {"visit_count": 0, "total_dwell_ms": 0, "max_scroll_pct": None, "last_visited_at": None},
            )
        if include_nutrition:
            item["nutrition"] = nutrition_by_id.get(int(item["id"]))
        if include_curation:
            item["curation"] = curation_by_id.get(int(item["id"]))
        items.append(item)
    return {**metadata, "items": items}


@app.get("/items/search")
def ranked_search_items(
    q: str = Query(..., min_length=1, max_length=200),
    mode: str = Query("hybrid", pattern="^(fts|semantic|hybrid)$"),
    limit: int = Query(20, ge=1, le=100),
    source: Optional[str] = Query(None, pattern="^(plugin|import)$"),
    channel: Optional[str] = Query(None, min_length=1, max_length=32),
    from_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    to_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    include_attention: bool = Query(True),
    include_curation: bool = Query(False),
) -> Dict[str, Any]:
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(400, detail="from_ts cannot be greater than to_ts")
    q_clean = _validate_filter_text(q, "q")
    assert q_clean is not None
    channel_clean = _validate_filter_text(channel, "channel")
    with get_conn() as conn:
        conn.execute("BEGIN")
        payload = search_items(
            conn,
            db.DB_PATH,
            query=q_clean,
            mode=mode,
            limit=limit,
            source=source,
            channel=channel_clean,
            from_ts=from_ts,
            to_ts=to_ts,
            decode_json_fn=_read_stored_item_json,
        )
        if include_attention and payload["items"]:
            att_map = enrich_items_with_attention(conn, [int(r["id"]) for r in payload["items"]])
            for item in payload["items"]:
                item["attention"] = att_map.get(
                    int(item["id"]),
                    {"visit_count": 0, "total_dwell_ms": 0, "max_scroll_pct": None, "last_visited_at": None},
                )
    if include_curation and payload["items"]:
        curation_map = enrich_items_with_curation(db.DB_PATH, [int(r["id"]) for r in payload["items"]])
        for item in payload["items"]:
            item["curation"] = curation_map.get(int(item["id"]))
    return payload


@app.get("/items/{item_id}/similar")
def similar_items(
    item_id: int,
    limit: int = Query(5, ge=1, le=20),
) -> Dict[str, Any]:
    if not 1 <= item_id <= 2**63 - 1:
        raise HTTPException(404, detail="Record not found")
    with get_conn() as conn:
        conn.execute("BEGIN")
        exists = conn.execute("SELECT 1 FROM items WHERE id = ? LIMIT 1", (item_id,)).fetchone()
        if exists is None:
            raise HTTPException(404, detail="Record not found")
        related = find_related_items(
            conn,
            db.DB_PATH,
            item_id=item_id,
            limit=limit,
            decode_json_fn=_read_stored_item_json,
        )
    return {"item_id": item_id, "items": related}


@app.get("/dashboard/attention")
def dashboard_attention(
    days: int = Query(DEFAULT_VIS_DAYS, ge=1, le=365),
    from_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    to_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    tz_offset_minutes: Optional[int] = Query(None, ge=-840, le=840),
) -> Dict[str, Any]:
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(400, detail="from_ts cannot be greater than to_ts")
    now_ms = _now_ms()
    resolved_to = to_ts if to_ts is not None else now_ms
    resolved_from = from_ts if from_ts is not None else max(0, resolved_to - days * 86_400_000)
    if resolved_from > resolved_to:
        raise HTTPException(400, detail="from_ts cannot be greater than the resolved to_ts")
    resolved_tz = 0 if tz_offset_minutes is None else int(tz_offset_minutes)
    with get_conn() as conn:
        conn.execute("BEGIN")
        return build_attention_summary(
            conn,
            from_ts=resolved_from,
            to_ts=resolved_to,
            days=days,
            tz_offset_minutes=resolved_tz,
        )


def _global_statistics(*, force: bool, backfill_limit: int, record_run: bool) -> Dict[str, Any]:
    """Whole-library page counts, never windowed model scores.

    stats_daily is a compatibility projection only: old releases wrote arbitrary
    analysis windows there. Only explicitly versioned global run payloads can
    be reused, and all state/count/cache reads share a short write transaction.
    """
    day = datetime.now(timezone.utc).date().isoformat()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        item_state = _item_dataset_state(conn)
        max_created_at = int(item_state["max_created_at"])
        data_version = _stable_hash_payload(item_state)
        existing = conn.execute(
            "SELECT payload FROM analysis_runs WHERE day = ? ORDER BY id DESC LIMIT 1",
            (day,),
        ).fetchone()
        payload = None
        if not force and existing is not None:
            candidate = _load_analysis_cache(existing["payload"])
            if valid_global_statistics_cache(
                candidate, day=day, data_version=data_version, total_count=item_state["total_count"],
            ):
                payload = {**candidate, "cached": True, "embeddings_backfilled": 0}

        if payload is None:
            backfilled = _backfill_missing_embeddings(conn, limit=backfill_limit) if backfill_limit > 0 else 0
            content = conn.execute(
                "SELECT COUNT(*) AS measured, COUNT(DISTINCT content_hash) AS distinct_count "
                "FROM items WHERE content_hash IS NOT NULL AND content_hash != ''"
            ).fetchone()
            sample_count = int(content["measured"])
            repeat_ratio = ((sample_count - int(content["distinct_count"])) / sample_count
                            if sample_count else None)
            channel_rows = conn.execute("SELECT channel, COUNT(*) AS cnt FROM items GROUP BY channel").fetchall()
            channel_counts = {key: 0 for key in CHANNEL_CANONICAL_KEYS}
            for row in channel_rows:
                channel_counts[_canonicalize_channel_key(row["channel"])] += int(row["cnt"])
            payload = {
                "day": day,
                "total_count": int(item_state["total_count"]),
                "channel_counts": channel_counts,
                "repeat_ratio": repeat_ratio,
                "repeat_sample_count": sample_count,
                "repeat_metric": "duplicate_normalized_content_hash_fraction",
                "negative_ratio": None,
                "avg_sentiment": None,
                "generated_at": _now_ms(),
                "cached": False,
                "embeddings_backfilled": backfilled,
                "statistics_scope": "all_saved_pages",
                "statistics_version": 1,
                "data_version": data_version,
            }

        # Rewrite even a cache hit: this repairs old/mixed daily projections
        # without ever interpreting them as trustworthy global statistics.
        conn.execute(
            """
            INSERT INTO stats_daily (
                day, total_count, channel_counts, repeat_ratio, negative_ratio,
                avg_sentiment, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(day) DO UPDATE SET
                total_count=excluded.total_count,
                channel_counts=excluded.channel_counts,
                repeat_ratio=excluded.repeat_ratio,
                negative_ratio=excluded.negative_ratio,
                avg_sentiment=excluded.avg_sentiment,
                updated_at=excluded.updated_at
            """,
            (
                day,
                payload["total_count"],
                _as_json(payload["channel_counts"]),
                payload["repeat_ratio"],
                None,
                None,
                payload["generated_at"],
                payload["generated_at"],
            ),
        )
        if record_run or not payload["cached"]:
            conn.execute(
                """
                INSERT INTO analysis_runs (
                    day, total_count, channel_counts, repeat_ratio, negative_ratio, avg_sentiment,
                    payload, cached, item_max_created_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (day, payload["total_count"], _as_json(payload["channel_counts"]), payload["repeat_ratio"],
                 None, None, _as_json(payload), int(payload["cached"]), max_created_at, _now_ms()),
            )
        _prune_analysis_history(conn)
        return payload


@app.post("/analyze/run")
async def run_analysis(
    force: bool = Query(False),
    backfill_limit: int = Query(2000, ge=0, le=20000),
) -> Dict[str, Any]:
    return await run_owned_sync(_global_statistics, force=force, backfill_limit=backfill_limit, record_run=True)


@app.get("/analyze/history")
def analyze_history(limit: int = Query(20, ge=1, le=200)) -> Dict[str, Any]:
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) AS cnt FROM analysis_runs").fetchone()["cnt"]
        rows = conn.execute(
            """
            SELECT id, day, total_count, channel_counts, repeat_ratio, negative_ratio, avg_sentiment,
                   cached, item_max_created_at, created_at
            FROM analysis_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    runs: List[Dict[str, Any]] = []
    for row in rows:
        run = dict(row)
        _validate_stored_analysis(run)
        run["channel_counts"] = _read_stored_analysis(run.get("channel_counts"))
        run["cached"] = bool(run.get("cached", 0))
        runs.append(run)
    return {"total": int(total), "returned": len(runs), "runs": runs}


@app.post("/analyze/run_full")
async def run_full_analysis(
    force: bool = Query(False),
    from_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    to_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    limit_rows: int = Query(5000, ge=1, le=50000),
) -> Dict[str, Any]:
    return await run_owned_sync(
        _run_full_analysis_snapshot, force=force, from_ts=from_ts,
        to_ts=to_ts, limit_rows=limit_rows,
    )


def _failed_analysis_response(conn, job_id, started_at, input_count, status, message):
    duration = _now_ms() - started_at
    _update_analysis_job(
        conn, job_id, status=JOB_FAILED, error=message,
        metrics_json={"cache_hit": False, "input_count": input_count, "duration_ms": duration},
        duration_ms=duration, finished_at=_now_ms(),
    )
    # Returning lets the connection commit the failed job.
    return JSONResponse(status_code=status, content={"job_id": job_id, "status": JOB_FAILED, "detail": message})


def _run_full_analysis_snapshot(*, force, from_ts, to_ts, limit_rows):
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(
            status_code=400, detail="from_ts cannot be greater than to_ts"
        )
    day = datetime.now(timezone.utc).date().isoformat()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        item_state = _item_dataset_state(conn)
        revision = {key: item_state[key] for key in ("database_id", "revision")}
        max_created_at = int(item_state["max_created_at"])
        rows = _load_items_for_analysis(
            conn, from_ts=from_ts, to_ts=to_ts, limit_rows=limit_rows
        )
        input_count = len(rows)
        job_key = {
            "day": day,
            "from_ts": from_ts,
            "to_ts": to_ts,
            "limit_rows": limit_rows,
            "mode": "run_full",
            "schema_version": 2,
            "dataset": item_state,
        }
        onnx_sig = active_onnx_analysis_signature(db.DB_PATH)
        if onnx_sig is not None:
            job_key["onnx_models"] = onnx_sig
        curation_sig = curation_category_signature(db.DB_PATH)
        if curation_sig is not None:
            job_key["curation_sig"] = curation_sig
        input_hash = _stable_hash_payload(job_key)

        if not force:
            cached = conn.execute(
                """
                SELECT id, result_payload FROM analysis_jobs
                WHERE input_hash = ? AND item_max_created_at = ? AND status = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (input_hash, max_created_at, JOB_COMPLETED),
            ).fetchone()
            cached_payload = _load_analysis_cache(cached["result_payload"]) if cached else {}
            if cached and valid_full_analysis_cache(
                cached_payload, day=day, from_ts=from_ts, to_ts=to_ts,
                limit_rows=limit_rows, input_count=input_count,
            ):
                reused_from_job_id = int(cached["id"])
                job_id = _insert_analysis_job(
                    conn,
                    status=JOB_COMPLETED,
                    input_hash=input_hash,
                    day=day,
                    from_ts=from_ts,
                    to_ts=to_ts,
                    limit_rows=limit_rows,
                    item_max_created_at=max_created_at,
                    input_count=input_count,
                    cache_hit=True,
                )
                _update_analysis_job(
                    conn,
                    job_id,
                    status=JOB_COMPLETED,
                    result_payload={
                        **cached_payload,
                        "experimental": True,
                        "experimental_notice": EXPERIMENTAL_ANALYSIS_NOTICE,
                    },
                    metrics_json={
                        "cache_reuse_from_job_id": int(cached["id"]),
                        "input_count": input_count,
                        "cache_hit": True,
                    },
                    duration_ms=0,
                    started_at=_now_ms(),
                    finished_at=_now_ms(),
                )
                return {
                    "job_id": job_id,
                    "status": JOB_COMPLETED,
                    "cached": True,
                    "reused_from_job_id": reused_from_job_id,
                    "result": {
                        **cached_payload,
                        "experimental": True,
                        "experimental_notice": EXPERIMENTAL_ANALYSIS_NOTICE,
                    },
                }
        # not cached的情况也自然下落到这里
        job_id = _insert_analysis_job(
            conn,
            status=JOB_QUEUED,
            input_hash=input_hash,
            day=day,
            from_ts=from_ts,
            to_ts=to_ts,
            limit_rows=limit_rows,
            item_max_created_at=max_created_at,
            input_count=input_count,
            cache_hit=False,
        )
        started_at = _now_ms()
        _update_analysis_job(
            conn,
            job_id,
            status=JOB_RUNNING,
            started_at=started_at,
        )

    # Inference owns no SQLite connection or data-operation lock. Inserts can
    # proceed; destructive changes invalidate this snapshot before publication.
    failure = None
    try:
        pipeline = _run_lsj_pipeline(rows)
        now_ms = _now_ms()

        channel_counts: Dict[str, int] = {}
        for r in rows:
            key = _canonicalize_channel_key(r.get("channel"))
            channel_counts[key] = channel_counts.get(key, 0) + 1
        channel_counts = _normalize_channel_counts(channel_counts) or {
            key: 0 for key in CHANNEL_CANONICAL_KEYS
        }

        # Windowed experimental metrics belong only to their run/job.
        # stats_daily is reserved for whole-library basic page statistics.
        payload = {
            "day": day,
            "statistics_scope": "analysis_window",
            "statistics_version": 2,
            "experimental": True,
            "experimental_notice": EXPERIMENTAL_ANALYSIS_NOTICE,
            "analysis_status": "ready" if input_count else "empty",
            "repeat_metric": "legacy_adjacent_text_similarity_threshold_fraction",
            "window": {"from_ts": from_ts, "to_ts": to_ts, "limit_rows": limit_rows,
                       "input_count": input_count},
            "total_count": int(pipeline["input_count"]),
            "channel_counts": channel_counts,
            "category_counts": pipeline["category_counts"],
            "sentiment_counts": pipeline["sentiment_counts"],
            "comparison_count": pipeline["comparison_count"],
            "sentiment_count": pipeline["sentiment_count"],
            "polarity_count": pipeline["polarity_count"],
            "repeat_ratio": pipeline["repeat_ratio"],
            "negative_ratio": pipeline["negative_ratio"],
            "avg_sentiment": pipeline["avg_sentiment"],
            "quick_evaluation": pipeline["quick_evaluation"],
            "full_report": pipeline["full_report"],
            "pipeline_warning": pipeline.get("pipeline_warning"),
            "generated_at": now_ms,
            "cached": False,
        }
    except AnalysisUnavailableError:
        failure = (503, "Experimental analysis is unavailable; check the local analysis dependencies and configuration.")
    except ValueError:
        failure = (422, "Legacy scoring lacks complete valid measurements; use /dashboard/visualization for partial statistics.")
    except Exception:
        failure = (500, "Legacy analysis failed; no valid result was produced.")

    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _require_analysis_revision(conn, revision, job_id=job_id)
        if failure is not None:
            return _failed_analysis_response(conn, job_id, started_at, input_count, *failure)
        conn.execute("SAVEPOINT legacy_analysis_result")
        try:
            # Newly published reports must satisfy the same finite, UTF-8 and
            # depth contract as historical reads. Fail inside the savepoint.
            validate_analysis_value(payload)
            conn.execute(
                """
                INSERT INTO analysis_runs (
                    day, total_count, channel_counts, repeat_ratio, negative_ratio, avg_sentiment,
                    payload, cached, item_max_created_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    day,
                    int(pipeline["input_count"]),
                    _as_json(channel_counts),
                    payload["repeat_ratio"],
                    payload["negative_ratio"],
                    payload["avg_sentiment"],
                    # Reject non-finite legacy reports inside the savepoint;
                    # never persist a completed job with invalid JSON numbers.
                    json.dumps(payload, ensure_ascii=False, allow_nan=False),
                    0,
                    max_created_at,
                    now_ms,
                ),
            )
            duration_ms = _now_ms() - started_at
            _update_analysis_job(
                conn,
                job_id,
                status=JOB_COMPLETED,
                result_payload=payload,
                metrics_json={
                    "cache_hit": False,
                    "input_count": input_count,
                    "duration_ms": duration_ms,
                },
                duration_ms=duration_ms,
                finished_at=_now_ms(),
            )
            conn.execute("RELEASE legacy_analysis_result")
            return {
                "job_id": job_id,
                "status": JOB_COMPLETED,
                "cached": False,
                "result": payload,
            }
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK TO legacy_analysis_result")
                conn.execute("RELEASE legacy_analysis_result")
            else:
                # A whole-transaction rollback removes the savepoint and
                # releases the writer; another change may now own this data.
                conn.execute("BEGIN IMMEDIATE")
                _require_analysis_revision(conn, revision, job_id=job_id)
            return _failed_analysis_response(
                conn, job_id, started_at, input_count, 500,
                "Legacy analysis failed; no valid result was produced.",
            )


@app.get("/analyze/jobs/{job_id}")
def get_analyze_job(job_id: int) -> Dict[str, Any]:
    with get_conn() as conn:
        row = _get_job_row(conn, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="job not found")
    return row


@app.get("/analyze/result/{job_id}")
def get_analyze_result(job_id: int) -> Dict[str, Any]:
    with get_conn() as conn:
        row = _get_job_row(conn, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="job not found")
    if row.get("status") != JOB_COMPLETED:
        raise HTTPException(
            status_code=409, detail=f"job not completed: {row.get('status')}"
        )
    return {
        "job_id": row["id"],
        "status": row["status"],
        "result": row.get("result_payload"),
        "metrics": row.get("metrics_json"),
        "cache_hit": row.get("cache_hit"),
    }


@app.get("/dashboard/summary")
async def dashboard_summary() -> Dict[str, Any]:
    return await run_owned_sync(_global_statistics, force=False, backfill_limit=2000, record_run=False)


# 以下路由用于“后端->逻辑”的接口
def _require_analysis_revision(conn: Any, expected: Dict[str, Any], *, job_id: Optional[int] = None) -> None:
    actual = dict(conn.execute("SELECT database_id, revision FROM items_revision WHERE singleton = 1").fetchone())
    job = None if job_id is None else conn.execute("SELECT status FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
    job_inactive = job_id is not None and (job is None or job["status"] != JOB_RUNNING)
    if actual != expected or job_inactive:
        if job_id is not None:
            # A delete/restore may already have removed this job: UPDATE never
            # recreates it. Direct external updates can leave it present; finish
            # that job before raising so it cannot remain RUNNING indefinitely.
            _update_analysis_job(conn, job_id, status=JOB_FAILED,
                                 error="analysis snapshot expired", finished_at=_now_ms())
            conn.commit()
        raise HTTPException(409, detail={
            "code": "analysis_snapshot_expired",
            "message": "Records changed during analysis; run analysis again.",
        })


@app.get("/dashboard/visualization")
async def dashboard_visualization(
    days: int = Query(DEFAULT_VIS_DAYS, ge=1, le=90),
    from_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    to_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    limit_rows: int = Query(5000, ge=1, le=50000),
    force: bool = Query(False),
    tz_offset_minutes: Optional[int] = Query(None, ge=-840, le=840),
) -> Dict[str, Any]:
    return await run_owned_sync(
        _dashboard_visualization_snapshot, days=days, from_ts=from_ts,
        to_ts=to_ts, limit_rows=limit_rows, force=force,
        tz_offset_minutes=tz_offset_minutes,
    )


def _dashboard_visualization_snapshot(*, days, from_ts, to_ts, limit_rows, force, tz_offset_minutes=None):
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(
            status_code=400, detail="from_ts cannot be greater than to_ts"
        )

    now_ms = _now_ms()
    resolved_to_ts = to_ts if to_ts is not None else now_ms
    resolved_from_ts = (
        from_ts
        if from_ts is not None
        else max(0, resolved_to_ts - days * 24 * 60 * 60 * 1000)
    )
    if resolved_from_ts > resolved_to_ts:
        raise HTTPException(400, detail="from_ts cannot be greater than the resolved to_ts")

    day = datetime.now(timezone.utc).date().isoformat()
    with get_conn() as conn:
        # Keep the coverage count and selected rows in the same read snapshot.
        conn.execute("BEGIN")
        available_count = conn.execute(
            "SELECT COUNT(*) FROM items WHERE ts >= ? AND ts <= ?",
            (resolved_from_ts, resolved_to_ts),
        ).fetchone()[0]
        item_state = conn.execute(
            "SELECT COALESCE(MAX(created_at), 0) AS max_created_at, COALESCE(MAX(id), 0) AS max_id FROM items"
        ).fetchone()
        revision = dict(conn.execute("SELECT database_id, revision FROM items_revision WHERE singleton = 1").fetchone())
        max_created_at = int(item_state["max_created_at"] or 0)
        rows = _load_items_for_analysis(
            conn,
            from_ts=resolved_from_ts,
            to_ts=resolved_to_ts,
            limit_rows=limit_rows,
        )
        input_count = len(rows)
        resolved_offset = 0 if tz_offset_minutes is None else int(tz_offset_minutes)
        job_key = {
            "days": days,
            "from_ts": resolved_from_ts,
            "to_ts": resolved_to_ts,
            "limit_rows": limit_rows,
            "mode": "dashboard_visualization",
            "schema_version": 3,
            "data_revision": revision,
            "max_id": int(item_state["max_id"]),
        }
        if resolved_offset != 0:
            job_key["tz_offset_minutes"] = resolved_offset
        onnx_sig = active_onnx_analysis_signature(db.DB_PATH)
        if onnx_sig is not None:
            job_key["onnx_models"] = onnx_sig
        curation_sig = curation_category_signature(db.DB_PATH)
        if curation_sig is not None:
            job_key["curation_sig"] = curation_sig
        input_hash = _stable_hash_payload(job_key)

    # Release the read snapshot before writing job/cache metadata.
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _require_analysis_revision(conn, revision)
        if not force:
            cached = conn.execute(
                """
                SELECT id, result_payload FROM analysis_jobs
                WHERE input_hash = ? AND item_max_created_at = ? AND status = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (input_hash, max_created_at, JOB_COMPLETED),
            ).fetchone()
            if cached:
                cached_payload = _load_analysis_cache(cached["result_payload"])
                if _valid_visualization_cache(
                    cached_payload, from_ts=resolved_from_ts, to_ts=resolved_to_ts,
                    limit_rows=limit_rows, input_count=input_count, available_count=int(available_count),
                    tz_offset_minutes=resolved_offset,
                ):
                    reused_from_job_id = int(cached["id"])
                    cached_result = {
                        **cached_payload,
                        "cached": True,
                        "reused_from_job_id": reused_from_job_id,
                    }
                    job_id = _insert_analysis_job(
                        conn,
                        status=JOB_COMPLETED,
                        input_hash=input_hash,
                        day=day,
                        from_ts=resolved_from_ts,
                        to_ts=resolved_to_ts,
                        limit_rows=limit_rows,
                        item_max_created_at=max_created_at,
                        input_count=input_count,
                        cache_hit=True,
                    )
                    _update_analysis_job(
                        conn,
                        job_id,
                        status=JOB_COMPLETED,
                        result_payload=cached_result,
                        metrics_json={
                            "cache_reuse_from_job_id": reused_from_job_id,
                            "input_count": input_count,
                            "cache_hit": True,
                            "mode": "dashboard_visualization",
                        },
                        duration_ms=0,
                        started_at=_now_ms(),
                        finished_at=_now_ms(),
                    )
                    return cached_result

        job_id = _insert_analysis_job(
            conn,
            status=JOB_RUNNING,
            input_hash=input_hash,
            day=day,
            from_ts=resolved_from_ts,
            to_ts=resolved_to_ts,
            limit_rows=limit_rows,
            item_max_created_at=max_created_at,
            input_count=input_count,
            cache_hit=False,
        )

    # Optional inference must not hold SQLite's writer lock and block collection
    # or deletion. Destructive changes invalidate the result before publication.
    started_at = _now_ms()
    payload = _build_visualization_result(
        rows,
        from_ts=resolved_from_ts,
        to_ts=resolved_to_ts,
        limit_rows=limit_rows,
        tz_offset_minutes=resolved_offset,
    )
    payload["window"]["available_count"] = int(available_count)
    payload["window"]["truncated"] = available_count > len(rows)
    payload["cached"] = False
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _require_analysis_revision(conn, revision, job_id=job_id)
        conn.execute("SAVEPOINT visualization_result")
        try:
            # Validate the persisted JSON representation: hourly keys are
            # integers in metrics and have always become strings on the wire.
            # Keep serialization and partial write effects in one boundary.
            payload = load_analysis_json(json.dumps(payload, ensure_ascii=False, allow_nan=False))
            _update_analysis_job(
                conn,
                job_id,
                status=JOB_FAILED if payload["analysis_status"] in {"failed", "unavailable"} else JOB_COMPLETED,
                result_payload=payload,
                metrics_json={
                    "input_count": input_count,
                    "cache_hit": False,
                    "mode": "dashboard_visualization",
                    "pipeline_warning": payload.get("pipeline_warning"),
                },
                duration_ms=_now_ms() - started_at,
                started_at=started_at,
                finished_at=_now_ms(),
            )
            conn.execute("RELEASE visualization_result")
            return payload
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK TO visualization_result")
                conn.execute("RELEASE visualization_result")
            else:
                # SQLite can abort the entire transaction (including its
                # savepoints). Reacquire and recheck before recording failure.
                conn.execute("BEGIN IMMEDIATE")
                _require_analysis_revision(conn, revision, job_id=job_id)
            return _failed_analysis_response(
                conn, job_id, started_at, input_count, 500,
                "Visualization analysis failed; no valid result was produced.",
            )


@app.get("/inference/status")
def inference_status() -> Dict[str, Any]:
    with get_conn() as conn:
        return get_inference_status(conn, db.DB_PATH)


def _reindex_embeddings_sync(*, force: bool, limit: int) -> Dict[str, Any]:
    active_model, active_dim, tier = active_embedding_spec(db.DB_PATH)
    now_ms = _now_ms()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if force:
            rows = conn.execute(
                """
                SELECT id, title, text
                FROM items
                ORDER BY id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT i.id, i.title, i.text
                FROM items AS i
                LEFT JOIN embeddings AS e ON e.item_id = i.id
                WHERE e.item_id IS NULL OR e.model IS NOT ? OR e.dim IS NOT ? OR e.vector IS NULL
                ORDER BY i.id ASC
                LIMIT ?
                """,
                (active_model, active_dim, limit),
            ).fetchall()

        reindexed = 0
        chunk_size = 128
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            inputs = [_embedding_input_text(r["title"], r["text"]) for r in chunk]
            vecs, model_id, dim = embed_texts(inputs, db_path=db.DB_PATH)
            params = [
                (int(r["id"]), _vector_to_blob(vec), None, model_id, dim, now_ms)
                for r, vec in zip(chunk, vecs)
            ]
            conn.executemany(
                """
                INSERT INTO embeddings (item_id, vector, vector_path, model, dim, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    vector=excluded.vector,
                    vector_path=excluded.vector_path,
                    model=excluded.model,
                    dim=excluded.dim,
                    created_at=excluded.created_at
                """,
                params,
            )
            reindexed += len(params)

        remaining = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM items AS i
                LEFT JOIN embeddings AS e ON e.item_id = i.id
                WHERE e.item_id IS NULL OR e.model IS NOT ? OR e.dim IS NOT ? OR e.vector IS NULL
                """,
                (active_model, active_dim),
            ).fetchone()[0]
        )
    invalidate_vector_cache(db.DB_PATH)
    return {
        "reindexed": reindexed,
        "remaining": remaining,
        "model": active_model,
        "dim": active_dim,
        "backend": tier,
    }


@app.post("/embeddings/reindex")
async def reindex_embeddings(
    force: bool = Query(False),
    limit: int = Query(5000, ge=1, le=50000),
) -> Dict[str, Any]:
    return await run_owned_sync(_reindex_embeddings_sync, force=force, limit=limit)


@app.post("/pair/request")
def request_extension_pairing(payload: PairingRequestPayload, request: Request) -> Dict[str, Any]:
    origin = (request.headers.get("origin") or "").strip()
    if not origin:
        raise HTTPException(status_code=403, detail="Origin required for pairing")
    try:
        return GLOBAL_PAIRING.create_pairing_request(
            origin=origin,
            client_name=payload.client_name,
            code_challenge=payload.code_challenge,
        )
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid pairing challenge")
    except OverflowError:
        raise HTTPException(status_code=429, detail="Too many pending pairing requests; approve or wait")


@app.post("/pair/claim")
def claim_extension_pairing(payload: PairingClaimPayload, request: Request) -> Dict[str, Any]:
    origin = (request.headers.get("origin") or "").strip()
    if not origin:
        raise HTTPException(status_code=403, detail="Origin required for pairing")
    try:
        status_label, vcode = GLOBAL_PAIRING.claim(
            request_id=payload.request_id,
            code_verifier=payload.code_verifier,
            origin=origin,
        )
    except PermissionError:
        raise HTTPException(status_code=403, detail="Pairing verification failed")

    if status_label == "approved":
        security = request.app.state.security
        return {
            "status": "approved",
            "collector_token": security.collector_token,
        }
    return {
        "status": status_label,
        "verification_code": vcode,
    }


@app.get("/pair/pending")
def list_pending_pairings() -> Dict[str, Any]:
    return {"pending": GLOBAL_PAIRING.list_pending()}


@app.post("/pair/approve/{request_id}")
def approve_extension_pairing(request_id: str, request: Request) -> Dict[str, Any]:
    if request.headers.get("X-IDM-Confirm") != "approve-pairing":
        raise HTTPException(status_code=400, detail="Explicit operation confirmation required")
    if not GLOBAL_PAIRING.resolve(request_id, approve=True):
        raise HTTPException(status_code=404, detail="Pairing request not found or expired")
    return {"approved": True, "request_id": request_id}


@app.post("/pair/reject/{request_id}")
def reject_extension_pairing(request_id: str, request: Request) -> Dict[str, Any]:
    if request.headers.get("X-IDM-Confirm") != "reject-pairing":
        raise HTTPException(status_code=400, detail="Explicit operation confirmation required")
    if not GLOBAL_PAIRING.resolve(request_id, approve=False):
        raise HTTPException(status_code=404, detail="Pairing request not found or expired")
    return {"rejected": True, "request_id": request_id}


@app.post("/desktop/exchange")
def exchange_desktop_bootstrap(payload: DesktopExchangePayload, request: Request) -> Dict[str, Any]:
    if not desktop_mode_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    origin = (request.headers.get("origin") or "").strip()
    if not GLOBAL_PAIRING.consume_desktop_bootstrap(payload.bootstrap_code, origin=origin):
        raise HTTPException(status_code=403, detail="Bootstrap ticket invalid or expired")
    return {"admin_token": request.app.state.security.admin_token}


@app.get("/dashboard/metabolism")
def dashboard_cognitive_metabolism(
    days: int = Query(7, ge=1, le=365),
    tz_offset_minutes: int = Query(0, ge=-840, le=840),
    diet_mode: Optional[str] = Query(None, pattern=r"^(balanced|deep_work|exploration|detox)$"),
) -> Dict[str, Any]:
    with get_conn() as conn:
        return compute_cognitive_metabolism(
            conn,
            db.DB_PATH,
            days=days,
            tz_offset_minutes=tz_offset_minutes,
            diet_mode=diet_mode,
        )


@app.post("/diet/mode")
def update_diet_mode(payload: DietModePayload) -> Dict[str, Any]:
    return set_active_diet_mode(db.DB_PATH, payload.mode)


@app.get("/diet/pulse")
def read_diet_pulse() -> Dict[str, Any]:
    return get_active_diet_mode(db.DB_PATH)


def _analyze_item_nutrition_sync(item_id: int, force: bool) -> Dict[str, Any]:
    with get_conn() as conn:
        card, cached = analyze_single_item_nutrition(conn, db.DB_PATH, item_id=item_id, force=force)
    return {"nutrition": card, "cached": cached, "experimental": True}


def _analyze_batch_nutrition_sync(limit: int, scope: str, force: bool) -> Dict[str, Any]:
    with get_conn() as conn:
        return analyze_batch_nutrition(conn, db.DB_PATH, limit=limit, scope=scope, force=force)


@app.get("/nutrition/config")
async def read_nutrition_config(probe_ollama: bool = Query(False)) -> Dict[str, Any]:
    if probe_ollama:
        return await run_owned_sync(get_public_llm_config, db_path=db.DB_PATH, probe_ollama=True)
    return get_public_llm_config(db.DB_PATH, probe_ollama=False)


@app.post("/nutrition/config")
async def update_nutrition_config(payload: NutritionConfigPayload, request: Request) -> Dict[str, Any]:
    if request.headers.get("X-IDM-Confirm") != "update-llm-config":
        raise HTTPException(status_code=400, detail="Explicit operation confirmation required")
    try:
        return await run_owned_sync(
            save_llm_config,
            db_path=db.DB_PATH,
            provider=payload.provider,
            base_url=payload.base_url,
            model=payload.model,
            allow_remote_api=payload.allow_remote_api,
            api_key=payload.api_key,
            clear_api_key=payload.clear_api_key,
        )
    except NutritionConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/nutrition/analyze/{item_id}")
async def run_item_nutrition(item_id: int, force: bool = Query(False)) -> Dict[str, Any]:
    if not 1 <= item_id <= 2**63 - 1:
        raise HTTPException(status_code=404, detail="Record not found")
    try:
        return await run_owned_sync(_analyze_item_nutrition_sync, item_id=item_id, force=force)
    except KeyError:
        raise HTTPException(status_code=404, detail="Record not found") from None
    except NutritionConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except NutritionInferenceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None


@app.post("/nutrition/analyze_batch")
async def run_batch_nutrition(payload: NutritionBatchPayload) -> Dict[str, Any]:
    try:
        return await run_owned_sync(
            _analyze_batch_nutrition_sync,
            limit=payload.limit,
            scope=payload.scope,
            force=payload.force,
        )
    except NutritionConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except NutritionInferenceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None


def _update_item_curation_sync(payload: ItemCurationPayload) -> Dict[str, Any]:
    with get_conn() as conn:
        conn.execute("BEGIN")
        curation = upsert_item_curation(
            conn,
            db.DB_PATH,
            item_id=payload.item_id,
            starred=payload.starred,
            digestion_override=payload.digestion_override,
            clear_digestion_override=payload.clear_digestion_override,
            custom_category=payload.custom_category,
            clear_custom_category=payload.clear_custom_category,
            custom_tags=payload.custom_tags,
            clear_custom_tags=payload.clear_custom_tags,
            now_ms=_now_ms(),
        )
    return {"curation": curation}


@app.post("/curation/item")
async def update_item_curation(payload: ItemCurationPayload, request: Request) -> Dict[str, Any]:
    if request.headers.get("X-IDM-Confirm") != "update-curation":
        raise HTTPException(status_code=400, detail="Explicit operation confirmation required")
    try:
        return await run_owned_sync(_update_item_curation_sync, payload=payload)
    except KeyError:
        raise HTTPException(status_code=404, detail="Record not found") from None
    except CurationValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None



@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
@app.get("/vite.svg", include_in_schema=False)
@app.get("/favicon.ico", include_in_schema=False)
def serve_root_ui(request: Request) -> Response:
    res = serve_ui_asset(request.url.path)
    if res is None:
        raise HTTPException(status_code=404, detail="Not Found")
    return res


@app.get("/assets/{asset_name}", include_in_schema=False)
def serve_bundle_asset(asset_name: str) -> Response:
    res = serve_ui_asset(f"/assets/{asset_name}")
    if res is None:
        raise HTTPException(status_code=404, detail="Not Found")
    return res


@app.get("/export/lsj")
async def export_lsj(
    from_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    to_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    limit_rows: int = Query(5000, ge=1, le=200000),
    view: str = Query("analysis", pattern="^(analysis|raw)$"),
    fmt: str = Query("json", pattern="^(json|jsonl|csv)$"),
) -> Any:
    """
    导出给 lsj 使用：
    - view=analysis: 含 analysis_text/channel/ts（推荐给分析）
    - view=raw: 接近原始采集字段
    - fmt=json|jsonl|csv
    """
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(
            status_code=400, detail="from_ts cannot be greater than to_ts"
        )

    return await export_io.prepare_export_response(
        transform=lambda rows, budget: _shape_export_rows(rows, view),
        from_ts=from_ts, to_ts=to_ts, limit_rows=limit_rows, fmt=fmt,
        columns=EXPORT_CSV_COLUMNS[view],
        metadata={"view": view, "from_ts": from_ts, "to_ts": to_ts},
        filename=f"lsj_export_{view}",
    )


@app.get("/export/lsj/training")
async def export_lsj_training(
    from_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    to_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    limit_rows: int = Query(5000, ge=1, le=200000),
    label_field: str = Query("channel", pattern="^(channel|source|curated)$"),
    fmt: str = Query("json", pattern="^(json|jsonl|csv)$"),
    # 新增参数
    bare: bool = Query(True, description="json格式时仅返回数组，适配 data_cleaning.py"),
    exclude_internal: bool = Query(
        True, description="过滤本地域名与非公网、组播 IP 字面量；不解析 DNS"
    ),
    exclude_auth_pages: bool = Query(True, description="过滤登录/oauth/授权回调等页面"),
    exclude_search_pages: bool = Query(False, description="过滤搜索结果页"),
    dedup_by_input: bool = Query(True, description="按 input 去重"),
    max_input_len: int = Query(1000, ge=50, le=5000),
) -> Any:
    """
    导出为 data_cleaning.py 友好结构:
    [{input, label, ts, url, title, source}]
    """
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(
            status_code=400, detail="from_ts cannot be greater than to_ts"
        )

    curated_map = get_all_curated_categories(db.DB_PATH) if label_field == "curated" else None

    return await export_io.prepare_export_response(
        transform=lambda rows, budget: _prepare_training_rows(
            rows, budget=budget, label_field=label_field,
            curated_labels=curated_map,
            exclude_internal=exclude_internal, exclude_auth_pages=exclude_auth_pages,
            exclude_search_pages=exclude_search_pages, dedup_by_input=dedup_by_input,
            max_input_len=max_input_len),
        from_ts=from_ts, to_ts=to_ts, limit_rows=limit_rows, fmt=fmt,
        columns=TRAINING_CSV_COLUMNS,
        metadata=None if bare else {"label_field": label_field, "from_ts": from_ts, "to_ts": to_ts},
        filename="lsj_training",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
