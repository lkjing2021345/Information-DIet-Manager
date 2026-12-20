"""Portable page-record backups; credentials and derived analysis are excluded."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from io import BytesIO
from typing import Literal, Optional

from fastapi import HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import db, export_io
from .db import get_conn, wal_enabled
from .models import IngestItem, MAX_INGEST_TS
from .owned_work import run_owned_sync
from .llm_nutrition import evict_item_nutrition, remove_nutrition_sidecar
from .search_engine import evict_item_from_search_index, remove_search_index
from .taste_curation import evict_item_curation, remove_curation_sidecar
from .utils import normalize_url, sanitize_ingest_url, sha256_hex

MAX_BACKUP_RECORDS = 10000
MAX_BACKUP_BYTES = 20 * 1024 * 1024
MAX_BACKUP_ROW_BYTES = 128 * 1024
BACKUP_PREPARE_SECONDS = 15
_clock = time.monotonic
FIELDS = ("url", "title", "text", "ts", "source", "lang", "channel", "author", "tags", "meta")


class PageBackup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["idm-page-records"]
    version: Literal[1]
    exported_at: int = Field(strict=True, ge=0)
    items: list[IngestItem] = Field(max_length=MAX_BACKUP_RECORDS)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def canonical_items(items) -> bytes:
    return json.dumps(items, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def clear_derived(conn):
    for table in ("analysis_jobs", "analysis_runs", "stats_daily"):
        conn.execute(f"DELETE FROM {table}")  # Constants, never user input.


def clear_all(conn):
    clear_derived(conn)
    conn.execute("DELETE FROM page_visits")
    conn.execute("DELETE FROM embeddings")
    conn.execute("DELETE FROM items")


def _checkpoint_wal_after_delete() -> None:
    if not wal_enabled():
        return
    try:
        with get_conn(timeout=1.0) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.OperationalError:
        pass


def require_confirmation(request: Request, value: str):
    if request.headers.get("X-IDM-Confirm") != value:
        raise HTTPException(400, "Explicit operation confirmation required")


class _BackupPreparationBudget:
    def __init__(self):
        self.deadline = _clock() + BACKUP_PREPARE_SECONDS
        self._last_timeout_ms: int | None = None

    def remaining(self):
        remaining = self.deadline - _clock()
        if remaining <= 0:
            raise HTTPException(503, "Backup preparation timed out; retry later",
                                headers={"Retry-After": "5"})
        return remaining

    def check_time(self):
        self.remaining()

    def set_busy_timeout(self, conn):
        # sqlite3's busy handler does not invoke the SQL progress callback.
        # Refresh the wait allowance as remaining time drops, without issuing
        # redundant PRAGMA statements on every row while capped at 5000 ms.
        milliseconds = min(5000, int(self.remaining() * 1000))
        if (self._last_timeout_ms is None
                or milliseconds < 250
                or abs(self._last_timeout_ms - milliseconds) >= 250):
            conn.execute(f"PRAGMA busy_timeout = {milliseconds}").close()
            self._last_timeout_ms = milliseconds

    def execute(self, conn, sql, parameters=()):
        self.set_busy_timeout(conn)
        cursor = conn.execute(sql, parameters)
        try:
            self.check_time()
            return cursor
        except BaseException:
            cursor.close()
            raise


def _backup_where(from_ts: Optional[int], to_ts: Optional[int]) -> tuple[str, tuple[int, ...]]:
    clauses: list[str] = []
    params: list[int] = []
    if from_ts is not None:
        clauses.append("ts >= ?")
        params.append(from_ts)
    if to_ts is not None:
        clauses.append("ts <= ?")
        params.append(to_ts)
    if not clauses:
        return "", ()
    return " WHERE " + " AND ".join(clauses), tuple(params)


def _read_backup_items(conn, budget, *, from_ts: Optional[int] = None, to_ts: Optional[int] = None):
    where_sql, params = _backup_where(from_ts, to_ts)
    with closing(budget.execute(conn, f"SELECT COUNT(*) FROM items{where_sql}", params)) as cursor:
        count = cursor.fetchone()[0]
    budget.check_time()
    if count > MAX_BACKUP_RECORDS:
        raise HTTPException(413, "Backup supports at most 10000 page records")
    # SQLite computes UTF-8 byte sizes before Python receives legacy values.
    # Only the backup's fields count; unexported hashes are never loaded.
    size_sql = " + ".join(f"COALESCE(length(CAST({field} AS BLOB)), 0)" for field in FIELDS)
    with closing(budget.execute(conn, f"SELECT id, ({size_sql}) AS byte_size FROM items{where_sql} ORDER BY id", params)) as cursor:
        items, encoded_records, size = [], [], 2
        seen_url_hashes = set()
        while True:
            budget.set_busy_timeout(conn)
            sized = cursor.fetchone()
            budget.check_time()
            if sized is None:
                break
            item_id, byte_size = sized
            if byte_size > MAX_BACKUP_ROW_BYTES:
                raise HTTPException(413, "Stored record exceeds backup row budget")
            with closing(budget.execute(conn, f"SELECT {', '.join(FIELDS)} FROM items WHERE id = ?", (item_id,))) as values:
                row = values.fetchone()
            budget.check_time()
            record = {key: row[key] for key in FIELDS}
            for key in ("tags", "meta"):
                budget.check_time()
                record[key] = json.loads(record[key]) if record[key] is not None else None
                budget.check_time()
            record = IngestItem.model_validate(record).model_dump(mode="json")
            budget.check_time()
            # Restoration hashes the validated URL, not a possibly absent or
            # stale legacy hash. A successful backup must be restorable.
            url_hash = sha256_hex(normalize_url(record["url"]))
            budget.check_time()
            if url_hash in seen_url_hashes:
                raise HTTPException(409, "Stored records contain duplicate normalized page URLs; backup cannot be restored")
            seen_url_hashes.add(url_hash)
            encoded_record = canonical_items(record)
            size += len(encoded_record) + int(bool(items))
            budget.check_time()
            if size > MAX_BACKUP_BYTES:
                raise HTTPException(413, "Backup exceeds 20 MiB")
            items.append(record)
            encoded_records.append(encoded_record)
    return items, b"[" + b",".join(encoded_records) + b"]"


def _prepare_backup_response(*, from_ts: Optional[int] = None, to_ts: Optional[int] = None):
    budget = _BackupPreparationBudget()
    budget.check_time()
    try:
        with get_conn(timeout=min(5.0, budget.remaining())) as conn:
            conn.set_progress_handler(lambda: int(_clock() >= budget.deadline), 1000)
            try:
                with closing(budget.execute(conn, "BEGIN")):
                    pass
                items, canonical_payload = _read_backup_items(conn, budget, from_ts=from_ts, to_ts=to_ts)
            finally:
                conn.set_progress_handler(None, 0)
        budget.check_time()
        digest = hashlib.sha256(canonical_payload).hexdigest()
        budget.check_time()
        payload = {"format": "idm-page-records", "version": 1, "exported_at": int(time.time() * 1000), "items": items, "sha256": digest}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        budget.check_time()
    except sqlite3.OperationalError:
        budget.check_time()
        raise HTTPException(503, "Backup database unavailable; retry later",
                            headers={"Retry-After": "5"}) from None
    except (ValueError, TypeError, ValidationError, RecursionError):
        budget.check_time()
        raise HTTPException(409, "Stored legacy records do not satisfy the current backup contract") from None
    if len(body) > MAX_BACKUP_BYTES:
        raise HTTPException(413, "Backup exceeds 20 MiB")
    # Preserve the existing bounded backup encoding. Its completed in-memory
    # artifact uses the same chunking, cancellation and lifetime as file exports.
    stream = BytesIO(body)
    try:
        budget.check_time()
        response = export_io.PreparedExportResponse(stream, len(body), fmt="json", filename="idm-pages-backup")
        response.headers["Content-Disposition"] = 'attachment; filename="idm-pages-backup.json"'
        return response
    except BaseException:
        stream.close()
        raise


def _delete_item_sync(item_id: int):
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if not 1 <= item_id <= 2**63 - 1 or not conn.execute("SELECT id FROM items WHERE id = ?", (item_id,)).fetchone():
            raise HTTPException(404, "Record not found")
        rev_before = conn.execute(
            "SELECT database_id, revision FROM items_revision WHERE singleton = 1"
        ).fetchone()
        conn.execute("DELETE FROM page_visits WHERE item_id = ?", (item_id,))
        conn.execute("DELETE FROM embeddings WHERE item_id = ?", (item_id,))
        conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
        clear_derived(conn)
        rev_after = int(
            conn.execute("SELECT revision FROM items_revision WHERE singleton = 1").fetchone()[0]
        )
        new_max_id = int(
            conn.execute("SELECT COALESCE(MAX(id), 0) FROM items").fetchone()[0]
        )
    evict_item_from_search_index(
        db.DB_PATH,
        item_id=item_id,
        database_id=str(rev_before["database_id"]),
        old_revision=int(rev_before["revision"]),
        new_revision=rev_after,
        new_max_id=new_max_id,
    )
    evict_item_nutrition(db.DB_PATH, item_id=item_id)
    evict_item_curation(db.DB_PATH, item_id=item_id)
    _checkpoint_wal_after_delete()
    return {"deleted": 1, "analysis_cleared": True}


def _delete_all_sync():
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        count = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        clear_all(conn)
    remove_search_index(db.DB_PATH)
    remove_nutrition_sidecar(db.DB_PATH)
    remove_curation_sidecar(db.DB_PATH)
    _checkpoint_wal_after_delete()
    return {"deleted": count, "analysis_cleared": True}


def install_data_routes(app, insert_items):
    @app.get("/data/backup")
    async def backup(
        from_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
        to_ts: Optional[int] = Query(None, ge=0, le=MAX_INGEST_TS),
    ):
        if from_ts is not None and to_ts is not None and from_ts > to_ts:
            raise HTTPException(400, "from_ts cannot be greater than to_ts")
        return await run_owned_sync(
            _prepare_backup_response,
            on_cancel=lambda response: response.close(),
            from_ts=from_ts,
            to_ts=to_ts,
        )

    @app.delete("/items/{item_id}")
    async def delete_item(item_id: int, request: Request):
        require_confirmation(request, "delete-record")
        return await run_owned_sync(_delete_item_sync, item_id=item_id)

    @app.delete("/data")
    async def delete_all(request: Request):
        require_confirmation(request, "delete-all")
        return await run_owned_sync(_delete_all_sync)

    @app.post("/data/restore")
    async def restore(
        request: Request,
        mode: Literal["replace", "merge"] = Query("replace"),
    ):
        require_confirmation(request, "merge-records" if mode == "merge" else "replace-records")
        try:
            raw = await request.json()
            if not isinstance(raw, dict) or type(raw.get("version")) is not int:
                raise ValueError()
            backup = PageBackup.model_validate(raw)
            digest = hashlib.sha256(canonical_items(raw["items"])).hexdigest()
            if digest != backup.sha256:
                raise ValueError()
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
            raise HTTPException(422, "Invalid, unsupported or damaged page-record backup") from None

        seen_url_hashes = {
            sha256_hex(normalize_url(sanitize_ingest_url(str(item.url))))
            for item in backup.items
        }
        if len(seen_url_hashes) != len(backup.items):
            raise HTTPException(422, "Backup contains duplicate normalized page URLs; nothing changed")

        def apply_restore():
            with get_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if mode == "replace":
                    clear_all(conn)
                inserted, duplicates = insert_items(backup.items, connection=conn, preserve_text=True)
                if mode == "replace" and duplicates:
                    raise HTTPException(422, "Backup contains duplicate normalized page URLs; nothing changed")
                if mode == "merge" and inserted > 0:
                    clear_derived(conn)
            if mode == "replace":
                remove_search_index(db.DB_PATH)
                remove_nutrition_sidecar(db.DB_PATH)
                remove_curation_sidecar(db.DB_PATH)
                _checkpoint_wal_after_delete()
                return {"restored": inserted, "analysis_cleared": True}
            return {
                "restored": inserted,
                "duplicates": duplicates,
                "mode": "merge",
                "analysis_cleared": inserted > 0,
            }

        return await run_owned_sync(apply_restore)
