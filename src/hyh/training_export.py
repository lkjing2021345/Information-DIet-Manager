"""Dataset export row shaping and privacy filters for training exports."""
from __future__ import annotations

import ipaddress
import re
from typing import Any, Dict, Iterable, Optional
from urllib.parse import urlparse

from . import export_io
from .analysis_json import load_analysis_json
from .ingestion_parsers import _clean_optional_str
from .utils import normalize_text

EXPORT_CSV_COLUMNS = {
    "analysis": ("id", "title", "url", "analysis_text", "text", "channel", "ts",
                 "source", "lang", "author", "tags", "meta"),
    "raw": ("id", "url", "title", "text", "ts", "source", "lang", "channel",
            "author", "tags", "meta", "created_at"),
}
TRAINING_CSV_COLUMNS = ("input", "label", "ts", "url", "title", "source")


def shape_export_rows(rows: Iterable[Dict[str, Any]], view: str) -> Iterable[Dict[str, Any]]:
    for r in rows:
        title = _clean_optional_str(r.get("title")) or ""
        text = _clean_optional_str(r.get("text")) or title

        tags = load_analysis_json(r.get("tags"))
        meta = load_analysis_json(r.get("meta"))

        if view == "analysis":
            yield {
                "id": r.get("id"),
                "title": title,
                "url": r.get("url"),
                "analysis_text": text,
                "text": text,
                "channel": _clean_optional_str(r.get("channel")) or "unknown",
                "ts": r.get("ts"),
                "source": r.get("source"),
                "lang": r.get("lang"),
                "author": r.get("author"),
                "tags": tags,
                "meta": meta,
            }
        else:  # raw
            yield {
                "id": r.get("id"),
                "url": r.get("url"),
                "title": title,
                "text": text,
                "ts": r.get("ts"),
                "source": r.get("source"),
                "lang": r.get("lang"),
                "channel": r.get("channel"),
                "author": r.get("author"),
                "tags": tags,
                "meta": meta,
                "created_at": r.get("created_at"),
            }


def _host_is_private(host: str) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    if not h:
        return False
    if h == "localhost" or h.endswith((".localhost", ".local")):
        return True
    try:
        address = ipaddress.ip_address(h)
    except ValueError:
        # Inspect the URL only: resolving a DNS name leaks browsing hosts and
        # cannot guarantee the address to which it will resolve in the future.
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    # Global/private flags alone miss some reserved, multicast and site-local IPs.
    return (not address.is_global or address.is_multicast or address.is_loopback
            or address.is_link_local or address.is_unspecified or address.is_reserved
            or (isinstance(address, ipaddress.IPv6Address) and address.is_site_local))


def _is_internal_url(url: str) -> bool:
    try:
        u = urlparse(url)
        return _host_is_private(u.hostname or "")
    except Exception:
        return False


def _is_auth_like(url: str, title: Optional[str] = None) -> bool:
    s = f"{url} {title or ''}".lower()
    keywords = [
        "login",
        "signin",
        "sign-in",
        "signup",
        "sign-up",
        "oauth",
        "authorize",
        "sso",
        "callback",
        "logout",
        "register",
        "captcha",
        "verify",
        "auth",
    ]
    return any(k in s for k in keywords)


def _is_search_like(url: str, title: Optional[str] = None) -> bool:
    s = f"{url} {title or ''}".lower()
    keywords = [
        "/search",
        "search?",
        "q=",
        "query=",
        "code search results",
        "google search",
    ]
    return any(k in s for k in keywords)


def _compress_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def prepare_training_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    budget: export_io.PreparationBudget,
    label_field: str,
    exclude_internal: bool,
    exclude_auth_pages: bool,
    exclude_search_pages: bool,
    dedup_by_input: bool,
    max_input_len: int,
    curated_labels: Optional[Dict[int, str]] = None,
) -> Iterable[Dict[str, Any]]:
    for r in rows:
        row_id = int(r["id"]) if r.get("id") is not None else -1
        if label_field == "curated":
            if not curated_labels or row_id not in curated_labels:
                continue
            resolved_label = curated_labels[row_id]
        else:
            resolved_label = _clean_optional_str(r.get(label_field)) or "unknown"

        url = str(r.get("url") or "")
        title = _clean_optional_str(r.get("title")) or ""
        text = _clean_optional_str(r.get("text")) or title

        if exclude_internal and _is_internal_url(url):
            continue
        if exclude_auth_pages and _is_auth_like(url, title):
            continue
        if exclude_search_pages and _is_search_like(url, title):
            continue

        input_text = _compress_ws(text)
        if not input_text:
            continue
        if len(input_text) > max_input_len:
            input_text = input_text[:max_input_len]

        label = resolved_label

        if dedup_by_input:
            key = normalize_text("", input_text)
            if budget.duplicate(key):
                continue

        yield {
            "input": input_text,
            "label": label,
            "ts": r.get("ts"),
            "url": url,
            "title": title,
            "source": r.get("source"),
        }
