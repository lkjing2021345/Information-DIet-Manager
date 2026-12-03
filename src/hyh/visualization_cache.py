"""Structural validation for cached dashboard visualization snapshots."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from .visualization_metrics import finite_metric


def format_timezone_label(tz_offset_minutes: Optional[int]) -> str:
    offset = 0 if tz_offset_minutes is None else int(tz_offset_minutes)
    if offset == 0:
        return "UTC"
    sign = "+" if offset > 0 else "-"
    hours, minutes = divmod(abs(offset), 60)
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def _cache_count(value: Any, maximum: int, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value <= maximum


def valid_visualization_series(value: Any, *, maximum: int, first_date: str, last_date: str) -> bool:
    """Check current daily chart fields, preserving independent missing metrics."""
    if not isinstance(value, list):
        return False
    previous_date = ""
    metric_counts = {
        "avg_polarity": ("polarity_count", -1),
        "avg_similarity": ("comparison_count", 0),
        "repeat_ratio": ("comparison_count", 0),
        "positive_ratio": ("sentiment_count", 0),
        "neutral_ratio": ("sentiment_count", 0),
        "negative_ratio": ("sentiment_count", 0),
    }
    for row in value:
        if not isinstance(row, dict) or not _cache_count(row.get("count"), maximum, 1):
            return False
        date = row.get("date")
        if not isinstance(date, str) or len(date) != 10 or not first_date <= date <= last_date:
            return False
        try:
            if datetime.fromisoformat(date).date().isoformat() != date or date <= previous_date:
                return False
        except ValueError:
            return False
        previous_date = date
        if any(not _cache_count(row.get(key), row["count"])
               for key in ("comparison_count", "sentiment_count", "polarity_count")):
            return False
        if row["polarity_count"] > row["sentiment_count"]:
            return False
        for key, (count_key, lower) in metric_counts.items():
            if key not in row:
                return False
            if row[count_key] == 0:
                if row[key] is not None:
                    return False
            elif finite_metric(row[key], lower, 1) is None:
                return False
        if row["sentiment_count"] and not math.isclose(
            sum(row[f"{label}_ratio"] for label in ("positive", "neutral", "negative")),
            1.0, abs_tol=1e-5,
        ):
            return False
    return sum(row["count"] for row in value) <= maximum


def valid_visualization_cache(
    payload: Dict[str, Any],
    *,
    from_ts: int,
    to_ts: int,
    limit_rows: int,
    input_count: int,
    available_count: int,
    tz_offset_minutes: Optional[int] = None,
    min_vis_records: int,
    max_ingest_ts: int,
    category_alias_map: Dict[str, str],
) -> bool:
    """Only reuse structurally complete schema-v3 chart results for this snapshot."""
    resolved_offset = 0 if tz_offset_minutes is None else int(tz_offset_minutes)
    expected_tz = format_timezone_label(resolved_offset)
    if (payload.get("analysis_status") != "ready" or payload.get("pipeline_warning")
            or input_count < min_vis_records or payload.get("date_timezone") != expected_tz
            or type(payload.get("minimum_records")) is not int
            or payload["minimum_records"] != min_vis_records
            or not _cache_count(payload.get("generated_at"), max_ingest_ts)
            or payload.get("category_aliases") != category_alias_map):
        return False
    window = payload.get("window")
    expected = {"from_ts": from_ts, "to_ts": to_ts, "limit_rows": limit_rows,
                "input_count": input_count, "processed_count": input_count,
                "available_count": available_count}
    if not isinstance(window, dict) or any(type(window.get(key)) is not int or window[key] != value
                                          for key, value in expected.items()):
        return False
    if window.get("truncated") is not (available_count > input_count):
        return False
    coverage = payload.get("coverage")
    coverage_keys = ("record_count", "timestamp_count", "category_count", "comparison_count", "sentiment_count")
    if not isinstance(coverage, dict) or any(not _cache_count(coverage.get(key), input_count)
                                            for key in coverage_keys):
        return False
    if coverage["record_count"] != input_count or coverage["comparison_count"] > input_count - 1:
        return False
    counts, categories, charts = payload.get("category_counts"), payload.get("categories"), payload.get("global")
    if not all(isinstance(value, dict) for value in (counts, categories, charts)):
        return False
    if (set(counts) - set(category_alias_map) or set(categories) != set(counts)
            or any(not _cache_count(count, input_count, 1) for count in counts.values())
            or sum(counts.values()) != coverage["category_count"]):
        return False
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    target_tz = timezone.utc if resolved_offset == 0 else timezone(timedelta(minutes=resolved_offset))
    first_date = (epoch + timedelta(milliseconds=from_ts)).astimezone(target_tz).date().isoformat()
    last_date = (epoch + timedelta(milliseconds=to_ts)).astimezone(target_tz).date().isoformat()
    series = charts.get("time_series")
    if not valid_visualization_series(series, maximum=input_count, first_date=first_date, last_date=last_date):
        return False
    if sum(row["count"] for row in series) != coverage["timestamp_count"]:
        return False
    missing_dates = input_count - coverage["timestamp_count"]
    if any(not coverage[key] - missing_dates <= sum(row[key] for row in series) <= coverage[key]
           for key in ("comparison_count", "sentiment_count")):
        return False
    by_date = {row["date"]: row for row in series}
    category_daily_counts: Dict[str, int] = {}
    for key, category in categories.items():
        if (not isinstance(category, dict) or category.get("label") != key
                or category.get("alias") != category_alias_map[key]
                or not valid_visualization_series(category.get("time_series"), maximum=counts[key],
                                                  first_date=first_date, last_date=last_date)):
            return False
        if sum(row["count"] for row in category["time_series"]) < counts[key] - missing_dates:
            return False
        for row in category["time_series"]:
            global_row = by_date.get(row["date"])
            if global_row is None or any(row[field] > global_row[field] for field in
                                         ("count", "comparison_count", "sentiment_count", "polarity_count")):
                return False
            category_daily_counts[row["date"]] = category_daily_counts.get(row["date"], 0) + row["count"]
    if any(count > by_date[date]["count"] for date, count in category_daily_counts.items()):
        return False
    distribution = charts.get("category_distribution")
    if not isinstance(distribution, dict) or set(distribution) != set(counts):
        return False
    if any(finite_metric(distribution[key], 0, 1) is None or not math.isclose(
        distribution[key], count / coverage["category_count"], abs_tol=1e-6,
    ) for key, count in counts.items()):
        return False
    sentiment = charts.get("sentiment_distribution")
    if (not isinstance(sentiment, dict) or set(sentiment) - {"positive", "neutral", "negative"}
            or any(finite_metric(value, 0, 1) is None or value <= 0 for value in sentiment.values())
            or bool(sentiment) != bool(coverage["sentiment_count"])):
        return False
    if sentiment and not math.isclose(sum(sentiment.values()), 1.0, abs_tol=1e-5):
        return False
    histogram, hourly = charts.get("similarity_histogram"), charts.get("hourly_distribution")
    bins = {"0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"}
    if (not isinstance(histogram, dict) or set(histogram) != (bins if coverage["comparison_count"] else set())
            or any(not _cache_count(value, input_count) for value in histogram.values())
            or sum(histogram.values()) != coverage["comparison_count"]):
        return False
    if (not isinstance(hourly, dict) or set(hourly) - {str(hour) for hour in range(24)}
            or any(not _cache_count(value, input_count, 1) for value in hourly.values())
            or sum(hourly.values()) != coverage["timestamp_count"]):
        return False
    return True
