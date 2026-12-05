"""Import payload normalization, CSV/JSON/JSONL parsing, and local char-gram embeddings."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import struct
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, UploadFile

from .models import IngestItem
from .utils import normalize_text

MAX_TEXT_LEN = 1000
EMBEDDING_DIM = 128
EMBEDDING_MODEL = "hash-chargram-v1"
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _as_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def _parse_tags(value: Any) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
        parts = [p.strip() for p in stripped.split("|") if p.strip()]
        return parts or None
    raise ValueError("tags must be a list, a supported text representation, or null")


def _parse_meta(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            raise ValueError("meta must contain a JSON object or null") from None
        if parsed is None or isinstance(parsed, dict):
            return parsed
    raise ValueError("meta must be an object or null")


def _coerce_int(value: Any, field: str) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise ValueError(f"Invalid {field}: {value!r}")


def _clean_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _clean_import_str(value: Any, field: str) -> Optional[str]:
    """Normalize an import text field without accepting non-string JSON values."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string or null")
    s = value.strip()
    return s if s else None


def _truncate_text(value: Optional[str], max_len: int = MAX_TEXT_LEN) -> Optional[str]:
    if value is None:
        return None
    return value[:max_len] if len(value) > max_len else value


def _prepare_item(raw: Dict[str, Any]) -> IngestItem:
    data = {str(k).strip(): v for k, v in raw.items() if k is not None}
    for key in ("url", "title", "text", "source", "lang", "channel", "author"):
        if key in data:
            data[key] = _clean_import_str(data.get(key), key)
    if "tags" in data:
        data["tags"] = _parse_tags(data.get("tags"))
    if "meta" in data:
        data["meta"] = _parse_meta(data.get("meta"))
    title = data.get("title")
    text = data.get("text")
    if text is None and title:
        text = title
    data["text"] = _truncate_text(text)
    if "ts" in data:
        data["ts"] = _coerce_int(data.get("ts"), "ts")
    return IngestItem(**data)


def _embedding_input_text(title: Optional[str], text: Optional[str]) -> str:
    clean_title = _clean_optional_str(title) or ""
    clean_body = _clean_optional_str(text) or ""
    if clean_body == clean_title:
        clean_body = ""
    normalized = normalize_text(clean_title, clean_body)
    return _truncate_text(normalized, max_len=MAX_TEXT_LEN) or ""


def _vector_to_blob(vector: List[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _hashed_chargram_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    vec = [0.0] * dim
    tokens = _WORD_RE.findall(text)
    if not tokens:
        return vec
    for tok in tokens:
        grams: List[str]
        if len(tok) < 3:
            grams = [tok]
        else:
            grams = [tok[i : i + 3] for i in range(len(tok) - 2)]
        for gram in grams:
            h = int.from_bytes(
                hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(),
                "little",
            )
            idx = h % dim
            sign = 1.0 if ((h >> 1) & 1) == 0 else -1.0
            vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _read_upload(file: UploadFile) -> str:
    raw = file.file.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Only UTF-8 files are supported.")


def _load_items_from_csv(text: str) -> List[Dict[str, Any]]:
    # Excel and several Windows export tools prefix UTF-8 files with a BOM.
    # It is metadata, not part of the first column name.
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    rows: List[Dict[str, Any]] = []
    for row in reader:
        cleaned = {k: (v if v != "" else None) for k, v in row.items()}
        rows.append(cleaned)
    return rows


def _load_items_from_json(text: str) -> List[Dict[str, Any]]:
    stripped = text.lstrip("\ufeff").strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        payload = json.loads(stripped)
        if not isinstance(payload, list):
            raise HTTPException(status_code=400, detail="JSON array expected.")
        return payload
    if stripped.startswith("{"):
        payload = json.loads(stripped)
        if isinstance(payload, dict) and "items" in payload:
            items = payload["items"]
            if not isinstance(items, list):
                raise HTTPException(status_code=400, detail="`items` must be a list.")
            return items
        return [payload]
    raise HTTPException(status_code=400, detail="Unsupported JSON format.")


def _load_items_from_jsonl(text: str) -> List[Dict[str, Any]]:
    stripped = text.lstrip("\ufeff").strip()
    if not stripped:
        return []
    items: List[Dict[str, Any]] = []
    for line in stripped.splitlines():
        if not line.strip():
            continue
        items.append(json.loads(line))
    return items
