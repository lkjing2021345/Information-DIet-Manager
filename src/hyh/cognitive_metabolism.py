"""Cognitive Metabolism Engine: 3-Ring Nutrition Metrics, 24h Circadian Spectrum,
Deterministic 256-d Semantic PCA Constellation, Serendipity Resurfacing, and Diet Modes.

Strictly separates measured attention telemetry (page_visits) from experimental
vector/semantic dispersion, never fabricating values when inputs are absent.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .local_analysis_pipeline import classify_items_categories
from .taste_curation import enrich_items_with_curation, summarize_feed_snacking

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None  # type: ignore[assignment]


VALID_DIET_MODES: dict[str, dict[str, Any]] = {
    "balanced": {
        "id": "balanced",
        "target_deep_pct": 35.0,
        "max_rapid_switch_pct": 35.0,
        "target_entropy_pct": 50.0,
        "restricted_channels": [],
    },
    "deep_work": {
        "id": "deep_work",
        "target_deep_pct": 55.0,
        "max_rapid_switch_pct": 20.0,
        "target_entropy_pct": 35.0,
        "restricted_channels": ["ent", "soc"],
    },
    "exploration": {
        "id": "exploration",
        "target_deep_pct": 30.0,
        "max_rapid_switch_pct": 40.0,
        "target_entropy_pct": 68.0,
        "restricted_channels": [],
    },
    "detox": {
        "id": "detox",
        "target_deep_pct": 40.0,
        "max_rapid_switch_pct": 15.0,
        "target_entropy_pct": 45.0,
        "restricted_channels": ["ent", "soc", "news"],
    },
}

_MODE_LOCK = threading.Lock()
_MEMORY_MODES: dict[str, tuple[str, int]] = {}


def _mode_sidecar_path(db_path: str | Path) -> Path | None:
    raw = str(db_path or "")
    if not raw or raw == ":memory:" or raw.startswith("file::memory:"):
        return None
    p = Path(raw)
    return p.with_name(f"{p.name}.diet_mode.json")


def get_active_diet_mode(db_path: str | Path) -> dict[str, Any]:
    key = str(db_path)
    with _MODE_LOCK:
        sidecar = _mode_sidecar_path(db_path)
        if sidecar is not None and sidecar.is_file():
            try:
                payload = json.loads(sidecar.read_text(encoding="utf-8"))
                mode_id = str(payload.get("mode", "balanced"))
                updated_at = int(payload.get("updated_at", 0))
                if mode_id in VALID_DIET_MODES:
                    _MEMORY_MODES[key] = (mode_id, updated_at)
            except Exception:
                pass
        mode_id, updated_at = _MEMORY_MODES.get(key, ("balanced", 0))
    spec = VALID_DIET_MODES.get(mode_id, VALID_DIET_MODES["balanced"])
    return {
        "mode": spec["id"],
        "updated_at": updated_at,
        "targets": {
            "target_deep_pct": spec["target_deep_pct"],
            "max_rapid_switch_pct": spec["max_rapid_switch_pct"],
            "target_entropy_pct": spec["target_entropy_pct"],
            "restricted_channels": list(spec["restricted_channels"]),
        },
    }


def set_active_diet_mode(db_path: str | Path, mode: str) -> dict[str, Any]:
    clean = str(mode or "").strip().lower()
    if clean not in VALID_DIET_MODES:
        raise ValueError(f"Unsupported diet mode: {mode!r}")
    now_ms = int(time.time() * 1000)
    key = str(db_path)
    with _MODE_LOCK:
        _MEMORY_MODES[key] = (clean, now_ms)
        sidecar = _mode_sidecar_path(db_path)
        if sidecar is not None and sidecar.parent.is_dir():
            tmp = sidecar.with_suffix(".tmp")
            try:
                tmp.write_text(
                    json.dumps({"mode": clean, "updated_at": now_ms}, ensure_ascii=False),
                    encoding="utf-8",
                )
                tmp.replace(sidecar)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
    return get_active_diet_mode(db_path)


def _hostname(url: str | None) -> str:
    if not url:
        return ""
    try:
        return (urlparse(url).hostname or "").lower()
    except Exception:
        return ""


def _decode_f32_blob(blob: bytes | memoryview, dim: int) -> list[float] | None:
    raw = bytes(blob)
    if dim <= 0 or len(raw) != dim * 4:
        return None
    if _np is not None:
        arr = _np.frombuffer(raw, dtype="<f4")
        if not bool(_np.all(_np.isfinite(arr))):
            return None
        return arr.astype(float).tolist()
    import struct
    vals = list(struct.unpack(f"<{dim}f", raw))
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals


def _project_pca_2d(vectors: list[list[float]]) -> list[tuple[float, float]]:
    """Deterministic 2D PCA projection with canonical sign orientation in [-1, 1]."""
    n = len(vectors)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]
    if n == 2:
        return [(-0.55, 0.0), (0.55, 0.0)]

    if _np is not None:
        mat = _np.asarray(vectors, dtype=_np.float64)
        centered = mat - mat.mean(axis=0, keepdims=True)
        max_abs = float(_np.max(_np.abs(centered)))
        if max_abs < 1e-9:
            # Identical embeddings: arrange cleanly on a small tight cluster ring
            return [
                (round(0.18 * math.cos(2 * math.pi * i / n), 4), round(0.18 * math.sin(2 * math.pi * i / n), 4))
                for i in range(n)
            ]
        u, s, _vt = _np.linalg.svd(centered, full_matrices=False)
        coords = u[:, :2] * s[:2]
        if coords.shape[1] < 2:
            coords = _np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
        # Canonicalize sign using first non-zero element of each component
        for col in range(2):
            col_vals = coords[:, col]
            idx = int(_np.argmax(_np.abs(col_vals)))
            if col_vals[idx] < 0:
                coords[:, col] = -col_vals
            peak = float(_np.max(_np.abs(coords[:, col])))
            if peak > 1e-9:
                coords[:, col] = coords[:, col] / peak
        return [(round(float(coords[i, 0]), 4), round(float(coords[i, 1]), 4)) for i in range(n)]

    # Pure-Python fallback: project onto two orthogonal halves of centered dimensions
    dim = len(vectors[0])
    mean = [sum(row[d] for row in vectors) / n for d in range(dim)]
    half = max(1, dim // 2)
    raw_xy = []
    for row in vectors:
        cx = sum((row[d] - mean[d]) for d in range(half))
        cy = sum((row[d] - mean[d]) for d in range(half, dim))
        raw_xy.append((cx, cy))
    peak_x = max(max(abs(x) for x, _ in raw_xy), 1e-9)
    peak_y = max(max(abs(y) for _, y in raw_xy), 1e-9)
    return [(round(x / peak_x, 4), round(y / peak_y, 4)) for x, y in raw_xy]


def compute_cognitive_metabolism(
    conn: sqlite3.Connection,
    db_path: str | Path,
    *,
    days: int = 7,
    tz_offset_minutes: int = 0,
    diet_mode: str | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Compute real 3-ring metabolism, 24h circadian spectrum, 256-d constellation & serendipity."""
    current_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    clamped_days = max(1, min(365, int(days)))
    cutoff_ms = current_ms - clamped_days * 86_400_000
    offset_ms = int(tz_offset_minutes) * 60_000

    active_mode = get_active_diet_mode(db_path)
    if diet_mode and diet_mode in VALID_DIET_MODES:
        spec = VALID_DIET_MODES[diet_mode]
        active_mode = {
            "mode": spec["id"],
            "updated_at": active_mode["updated_at"],
            "targets": {
                "target_deep_pct": spec["target_deep_pct"],
                "max_rapid_switch_pct": spec["max_rapid_switch_pct"],
                "target_entropy_pct": spec["target_entropy_pct"],
                "restricted_channels": list(spec["restricted_channels"]),
            },
        }

    # 1. Measured Attention Rings + Dual-Ledger Feed Snacking + Previous-Window Delta
    def _query_visit_window(start_ts: int, end_ts: int) -> tuple[int, int, int, int, int, int]:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_visits,
                COALESCE(SUM(CASE WHEN active_dwell_ms > 0 THEN 1 ELSE 0 END), 0) AS measured_visits,
                COALESCE(SUM(active_dwell_ms), 0) AS total_dwell_ms,
                COALESCE(SUM(CASE
                    WHEN active_dwell_ms >= 90000 OR (active_dwell_ms >= 45000 AND COALESCE(max_scroll_pct, 0) >= 60)
                    THEN active_dwell_ms ELSE 0 END), 0) AS deep_dwell_ms,
                COALESCE(SUM(CASE
                    WHEN active_dwell_ms >= 90000 OR (active_dwell_ms >= 45000 AND COALESCE(max_scroll_pct, 0) >= 60)
                    THEN 1 ELSE 0 END), 0) AS deep_visits,
                COALESCE(SUM(CASE WHEN active_dwell_ms > 0 AND active_dwell_ms < 15000 THEN 1 ELSE 0 END), 0) AS shallow_visits
            FROM page_visits
            WHERE visited_at >= ? AND visited_at <= ?
            """,
            (start_ts, end_ts),
        ).fetchone()
        return (
            int(agg["total_visits"] or 0),
            int(agg["measured_visits"] or 0),
            int(agg["total_dwell_ms"] or 0),
            int(agg["deep_dwell_ms"] or 0),
            int(agg["deep_visits"] or 0),
            int(agg["shallow_visits"] or 0),
        )

    def _compute_ring_rates(
        v_measured: int,
        v_dwell: int,
        v_deep_dwell: int,
        v_shallow: int,
        f_sessions: int,
        f_dwell: int,
    ) -> tuple[float | None, float | None, float | None]:
        combined_sessions = v_measured + f_sessions
        combined_dwell = v_dwell + f_dwell
        if combined_sessions > 0 and combined_dwell > 0:
            d_pct = round(min(100.0, (v_deep_dwell / combined_dwell) * 100.0), 1)
            r_pct = round(((v_shallow + f_sessions) / combined_sessions) * 100.0, 1)
            c_pct = round(max(0.0, 100.0 - r_pct), 1)
            return d_pct, r_pct, c_pct
        return None, None, None

    total_visits, measured_visits, total_dwell_ms, deep_dwell_ms, deep_visits, shallow_visits = (
        _query_visit_window(cutoff_ms, current_ms)
    )
    feed_summary = summarize_feed_snacking(
        db_path,
        from_ts=cutoff_ms,
        to_ts=current_ms,
        tz_offset_minutes=tz_offset_minutes,
    )
    feed_dwell_ms = int(feed_summary["total_dwell_ms"] or 0)
    feed_sessions_count = int(feed_summary["session_count"] or 0)

    deep_signal_pct, rapid_switch_pct, focus_calm_pct = _compute_ring_rates(
        measured_visits, total_dwell_ms, deep_dwell_ms, shallow_visits, feed_sessions_count, feed_dwell_ms
    )

    prev_from_ms = cutoff_ms - clamped_days * 86_400_000
    prev_to_ms = cutoff_ms - 1
    _, prev_measured, prev_dwell, prev_deep_dwell, _, prev_shallow = _query_visit_window(prev_from_ms, prev_to_ms)
    prev_feed = summarize_feed_snacking(db_path, from_ts=prev_from_ms, to_ts=prev_to_ms, tz_offset_minutes=tz_offset_minutes)
    prev_feed_dwell = int(prev_feed["total_dwell_ms"] or 0)
    prev_feed_sessions = int(prev_feed["session_count"] or 0)
    prev_deep_pct, _, prev_calm_pct = _compute_ring_rates(
        prev_measured, prev_dwell, prev_deep_dwell, prev_shallow, prev_feed_sessions, prev_feed_dwell
    )

    if prev_deep_pct is not None and deep_signal_pct is not None and focus_calm_pct is not None and prev_calm_pct is not None:
        window_delta: dict[str, Any] = {
            "has_baseline": True,
            "deep_pct_delta": round(deep_signal_pct - prev_deep_pct, 1),
            "focus_calm_delta": round(focus_calm_pct - prev_calm_pct, 1),
            "feed_dwell_delta_ms": feed_dwell_ms - prev_feed_dwell,
            "prev_measured_visits": prev_measured + prev_feed_sessions,
        }
    else:
        window_delta = {
            "has_baseline": False,
            "deep_pct_delta": None,
            "focus_calm_delta": None,
            "feed_dwell_delta_ms": None,
            "prev_measured_visits": 0,
        }

    # 2. Circadian 24h buckets (items + visits + portal feed snacking)
    circadian = [
        {"hour": h, "item_count": 0, "visit_count": 0, "dwell_ms": 0, "deep_dwell_ms": 0, "feed_dwell_ms": 0}
        for h in range(24)
    ]
    item_hour_rows = conn.execute(
        """
        SELECT CAST((((ts + ?) / 3600000) % 24 + 24) % 24 AS INTEGER) AS hr, COUNT(*) AS cnt
        FROM items
        WHERE ts IS NOT NULL AND ts >= ? AND ts <= ?
        GROUP BY hr
        """,
        (offset_ms, cutoff_ms, current_ms),
    ).fetchall()
    for row in item_hour_rows:
        hr = int(row["hr"])
        if 0 <= hr < 24:
            circadian[hr]["item_count"] = int(row["cnt"] or 0)

    visit_hour_rows = conn.execute(
        """
        SELECT
            CAST((((visited_at + ?) / 3600000) % 24 + 24) % 24 AS INTEGER) AS hr,
            COUNT(*) AS v_cnt,
            COALESCE(SUM(active_dwell_ms), 0) AS d_ms,
            COALESCE(SUM(CASE
                WHEN active_dwell_ms >= 90000 OR (active_dwell_ms >= 45000 AND COALESCE(max_scroll_pct, 0) >= 60)
                THEN active_dwell_ms ELSE 0 END), 0) AS deep_ms
        FROM page_visits
        WHERE visited_at >= ? AND visited_at <= ?
        GROUP BY hr
        """,
        (offset_ms, cutoff_ms, current_ms),
    ).fetchall()
    for row in visit_hour_rows:
        hr = int(row["hr"])
        if 0 <= hr < 24:
            circadian[hr]["visit_count"] = int(row["v_cnt"] or 0)
            circadian[hr]["dwell_ms"] = int(row["d_ms"] or 0)
            circadian[hr]["deep_dwell_ms"] = int(row["deep_ms"] or 0)
    for hr_key, f_ms in (feed_summary.get("hourly_dwell_ms") or {}).items():
        hr = int(hr_key)
        if 0 <= hr < 24 and int(f_ms or 0) > 0:
            circadian[hr]["feed_dwell_ms"] = int(f_ms)
            circadian[hr]["dwell_ms"] += int(f_ms)

    # 3. Load window items + 256-d embeddings for Perspective Entropy & Constellation
    window_rows = conn.execute(
        """
        SELECT
            i.id, i.url, i.title, SUBSTR(COALESCE(i.text, ''), 1, 1200) AS text_head, i.ts, i.channel,
            e.dim, e.vector,
            COALESCE(v.dwell_sum, 0) AS dwell_ms,
            v.max_scroll AS scroll_pct
        FROM items i
        LEFT JOIN embeddings e ON e.item_id = i.id
        LEFT JOIN (
            SELECT item_id, SUM(active_dwell_ms) AS dwell_sum, MAX(max_scroll_pct) AS max_scroll
            FROM page_visits
            WHERE item_id IS NOT NULL
            GROUP BY item_id
        ) v ON v.item_id = i.id
        WHERE (i.ts IS NULL OR (i.ts >= ? AND i.ts <= ?))
        ORDER BY COALESCE(i.ts, 0) DESC, i.id DESC
        LIMIT 160
        """,
        (cutoff_ms, current_ms),
    ).fetchall()

    embedded_items: list[dict[str, Any]] = []
    target_dim: int | None = None
    channel_counts: dict[str, int] = {}

    for row in window_rows:
        ch = str(row["channel"] or "other")
        channel_counts[ch] = channel_counts.get(ch, 0) + 1
        if row["vector"] is None or row["dim"] is None:
            continue
        dim = int(row["dim"])
        if target_dim is None:
            target_dim = dim
        if dim != target_dim:
            continue
        vec = _decode_f32_blob(row["vector"], dim)
        if vec is None:
            continue
        embedded_items.append({
            "id": int(row["id"]),
            "url": row["url"],
            "title": row["title"] or "",
            "text": row["text_head"] or "",
            "domain": _hostname(row["url"]),
            "channel": ch,
            "ts": row["ts"],
            "dwell_ms": int(row["dwell_ms"] or 0),
            "scroll_pct": int(row["scroll_pct"]) if row["scroll_pct"] is not None else None,
            "vec": vec,
        })

    # Compute O(N*D) Perspective Entropy
    perspective_entropy_pct: float | None = None
    mean_pairwise_similarity: float | None = None
    n_emb = len(embedded_items)
    if n_emb >= 3 and target_dim:
        if _np is not None:
            vmat = _np.asarray([it["vec"] for it in embedded_items], dtype=_np.float64)
            norms = _np.linalg.norm(vmat, axis=1, keepdims=True)
            norms = _np.where(norms > 1e-9, norms, 1.0)
            vmat = vmat / norms
            sum_vec = vmat.sum(axis=0)
            sum_norm_sq = float(_np.dot(sum_vec, sum_vec))
        else:
            sum_vec_py = [0.0] * target_dim
            for it in embedded_items:
                norm = math.sqrt(sum(x * x for x in it["vec"])) or 1.0
                for d, val in enumerate(it["vec"]):
                    sum_vec_py[d] += val / norm
            sum_norm_sq = sum(x * x for x in sum_vec_py)

        mean_cos = (sum_norm_sq - n_emb) / (n_emb * (n_emb - 1))
        mean_cos = max(-1.0, min(1.0, mean_cos))
        mean_pairwise_similarity = round(mean_cos, 4)
        angular_diversity = max(0.0, min(1.0, 1.0 - max(0.0, mean_cos)))

        total_ch = sum(channel_counts.values())
        if total_ch > 0 and len(channel_counts) > 1:
            shannon = -sum((c / total_ch) * math.log(c / total_ch) for c in channel_counts.values() if c > 0)
            norm_shannon = min(1.0, shannon / math.log(5.0))
        else:
            norm_shannon = 0.0

        perspective_entropy_pct = round(min(100.0, (0.76 * angular_diversity + 0.24 * norm_shannon) * 100.0), 1)

    # 4. Build 256-d Semantic Constellation (up to 120 stars for crisp visual density & full category coverage)
    galaxy_items = embedded_items[:120]
    constellation_nodes: list[dict[str, Any]] = []
    constellation_edges: list[dict[str, Any]] = []
    cross_domain_bridges = 0

    if len(galaxy_items) >= 3 and target_dim:
        galaxy_categories = classify_items_categories(galaxy_items, db_path=db_path)
        for it, cat_key in zip(galaxy_items, galaxy_categories):
            it["category"] = cat_key
        coords = _project_pca_2d([it["vec"] for it in galaxy_items])
        for it, (x, y) in zip(galaxy_items, coords):
            constellation_nodes.append({
                "id": it["id"],
                "title": it["title"],
                "url": it["url"],
                "domain": it["domain"],
                "channel": it["channel"],
                "category": it["category"],
                "ts": it["ts"],
                "x": x,
                "y": y,
                "dwell_ms": it["dwell_ms"],
                "scroll_pct": it["scroll_pct"],
            })

        # Pairwise cosine edges (120x120 is tiny: < 0.4ms in NumPy)
        g_len = len(galaxy_items)
        candidate_edges: list[tuple[float, int, int, bool]] = []
        if _np is not None:
            gmat = _np.asarray([it["vec"] for it in galaxy_items], dtype=_np.float32)
            gnorms = _np.linalg.norm(gmat, axis=1, keepdims=True)
            gnorms = _np.where(gnorms > 1e-9, gnorms, 1.0)
            gmat = gmat / gnorms
            sim_mat = gmat @ gmat.T
            for i in range(g_len):
                row_sims: list[tuple[float, int]] = []
                for j in range(g_len):
                    if i == j:
                        continue
                    s_val = float(sim_mat[i, j])
                    if s_val >= 0.28:
                        row_sims.append((s_val, j))
                row_sims.sort(reverse=True)
                for s_val, j in row_sims[:2]:
                    a, b = (i, j) if i < j else (j, i)
                    is_bridge = (
                        galaxy_items[a]["category"] != galaxy_items[b]["category"]
                        or galaxy_items[a]["channel"] != galaxy_items[b]["channel"]
                        or (
                            bool(galaxy_items[a]["domain"])
                            and bool(galaxy_items[b]["domain"])
                            and galaxy_items[a]["domain"] != galaxy_items[b]["domain"]
                        )
                    )
                    candidate_edges.append((s_val, a, b, is_bridge))
        else:
            for i in range(g_len):
                row_sims = []
                vi = galaxy_items[i]["vec"]
                for j in range(g_len):
                    if i == j:
                        continue
                    vj = galaxy_items[j]["vec"]
                    s_val = sum(x * y for x, y in zip(vi, vj))
                    if s_val >= 0.28:
                        row_sims.append((s_val, j))
                row_sims.sort(reverse=True)
                for s_val, j in row_sims[:2]:
                    a, b = (i, j) if i < j else (j, i)
                    is_bridge = (
                        galaxy_items[a]["category"] != galaxy_items[b]["category"]
                        or galaxy_items[a]["channel"] != galaxy_items[b]["channel"]
                    )
                    candidate_edges.append((s_val, a, b, is_bridge))

        seen_pairs: set[tuple[int, int]] = set()
        candidate_edges.sort(key=lambda t: t[0], reverse=True)
        for s_val, a, b, is_bridge in candidate_edges:
            if (a, b) in seen_pairs:
                continue
            seen_pairs.add((a, b))
            if is_bridge:
                cross_domain_bridges += 1
            constellation_edges.append({
                "source": galaxy_items[a]["id"],
                "target": galaxy_items[b]["id"],
                "similarity": round(s_val, 3),
                "bridge": is_bridge,
            })
            if len(constellation_edges) >= 110:
                break

    # 5. Serendipity Resurfacing: match recent reading focus against earlier archive gems
    serendipity_gems: list[dict[str, Any]] = []
    if target_dim:
        recent_focus = embedded_items[: min(5, len(embedded_items))]
        recent_ids = {it["id"] for it in recent_focus}
        if recent_focus:
            archive_rows = conn.execute(
                """
                SELECT
                    i.id, i.url, i.title, i.ts, i.channel,
                    e.dim, e.vector,
                    COALESCE(v.dwell_sum, 0) AS dwell_ms,
                    v.max_scroll AS scroll_pct
                FROM items i
                JOIN embeddings e ON e.item_id = i.id
                LEFT JOIN (
                    SELECT item_id, SUM(active_dwell_ms) AS dwell_sum, MAX(max_scroll_pct) AS max_scroll
                    FROM page_visits
                    WHERE item_id IS NOT NULL
                    GROUP BY item_id
                ) v ON v.item_id = i.id
                WHERE e.dim = ?
                ORDER BY COALESCE(i.ts, 0) ASC, i.id ASC
                LIMIT 400
                """,
                (target_dim,),
            ).fetchall()

            curation_by_id = enrich_items_with_curation(
                db_path, [int(r["id"]) for r in archive_rows]
            )
            scored_gems: list[tuple[float, dict[str, Any]]] = []
            for row in archive_rows:
                cand_id = int(row["id"])
                if cand_id in recent_ids:
                    continue
                cand_vec = _decode_f32_blob(row["vector"], target_dim)
                if cand_vec is None:
                    continue
                best_sim = -1.0
                best_anchor_title = ""
                for anchor in recent_focus:
                    sim = sum(a * b for a, b in zip(cand_vec, anchor["vec"]))
                    if sim > best_sim:
                        best_sim = sim
                        best_anchor_title = anchor["title"]
                if best_sim < 0.26:
                    continue
                dwell_ms = int(row["dwell_ms"] or 0)
                is_starred = bool(curation_by_id.get(cand_id, {}).get("starred"))
                depth_bonus = (1.0 + 0.12 * math.log1p(dwell_ms / 10000.0)) * (1.18 if is_starred else 1.0)
                rank_score = best_sim * depth_bonus
                scored_gems.append((
                    rank_score,
                    {
                        "id": cand_id,
                        "title": row["title"] or "",
                        "url": row["url"],
                        "domain": _hostname(row["url"]),
                        "channel": str(row["channel"] or "other"),
                        "ts": row["ts"],
                        "similarity_pct": int(round(min(99.0, max(1.0, best_sim * 100.0)))),
                        "anchor_title": best_anchor_title,
                        "dwell_ms": dwell_ms,
                        "scroll_pct": int(row["scroll_pct"]) if row["scroll_pct"] is not None else None,
                        "starred": is_starred,
                    },
                ))
            scored_gems.sort(key=lambda item: item[0], reverse=True)
            serendipity_gems = [item[1] for item in scored_gems[:3]]

    return {
        "schema_version": 1,
        "generated_at": current_ms,
        "window_days": clamped_days,
        "diet_mode": active_mode,
        "rings": {
            "deep_signal": {
                "score": deep_signal_pct,
                "target": active_mode["targets"]["target_deep_pct"],
                "provenance": "measured_visits",
                "total_visits": total_visits,
                "total_dwell_ms": total_dwell_ms + feed_dwell_ms,
                "deep_dwell_ms": deep_dwell_ms,
                "feed_dwell_ms": feed_dwell_ms,
            },
            "focus_calm": {
                "score": focus_calm_pct,
                "rapid_switch_pct": rapid_switch_pct,
                "target": round(100.0 - active_mode["targets"]["max_rapid_switch_pct"], 1),
                "provenance": "measured_visits",
                "shallow_visits": shallow_visits,
                "feed_sessions": feed_sessions_count,
            },
            "perspective_entropy": {
                "score": perspective_entropy_pct,
                "mean_similarity": mean_pairwise_similarity,
                "target": active_mode["targets"]["target_entropy_pct"],
                "provenance": "experimental_vector_entropy",
                "embedded_count": n_emb,
            },
        },
        "circadian_hours": circadian,
        "constellation": {
            "dim": target_dim,
            "node_count": len(constellation_nodes),
            "edge_count": len(constellation_edges),
            "cross_domain_bridges": cross_domain_bridges,
            "nodes": constellation_nodes,
            "edges": constellation_edges,
        },
        "serendipity": serendipity_gems,
        "feed_snacking": {
            "total_dwell_ms": feed_dwell_ms,
            "session_count": feed_sessions_count,
            "scroll_bursts": int(feed_summary.get("scroll_bursts") or 0),
            "top_hosts": list(feed_summary.get("top_hosts") or []),
        },
        "window_delta": window_delta,
    }
