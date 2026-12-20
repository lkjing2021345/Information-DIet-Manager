"""Verify legacy fetch_data module has no import-time filesystem or root-logger side effects."""
from __future__ import annotations

import importlib
import logging
import sqlite3
import sys

import pytest


def test_fetch_data_import_has_no_cwd_or_root_logger_side_effects(tmp_path, monkeypatch):
    nested_cwd = tmp_path / "a" / "b" / "c" / "d"
    nested_cwd.mkdir(parents=True)
    monkeypatch.chdir(nested_cwd)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)

    root_logger = logging.getLogger()
    before_handlers = list(root_logger.handlers)

    sys.modules.pop("src.lsj.src.algorithms.utils.fetch_data", None)
    module = importlib.import_module("src.lsj.src.algorithms.utils.fetch_data")

    assert list(root_logger.handlers) == before_handlers
    assert not (tmp_path / "a" / "logs").exists()
    assert not (tmp_path / "a" / "b" / "cache").exists()
    assert hasattr(module, "safe_extract_history")


def test_safe_extract_and_process_synthetic_history(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    from src.lsj.src.algorithms.utils import fetch_data

    synthetic_db = tmp_path / "SyntheticHistory"
    conn = sqlite3.connect(synthetic_db)
    try:
        conn.execute(
            "CREATE TABLE urls (url TEXT, title TEXT, visit_count INTEGER, last_visit_time INTEGER)"
        )
        # 2026-01-01T00:00:00Z in WebKit microseconds since 1601-01-01
        webkit_us = 13_411_785_600_000_000
        conn.execute(
            "INSERT INTO urls VALUES (?, ?, ?, ?)",
            ("https://github.com/example/repo", "Synthetic Repo", 3, webkit_us),
        )
        conn.commit()
    finally:
        conn.close()

    raw_df = fetch_data.safe_extract_history(history_path=str(synthetic_db))
    assert raw_df is not None and len(raw_df) == 1

    processed = fetch_data.process_history(raw_df)
    assert processed is not None
    assert processed["domain"].iloc[0] == "github.com"
    items = fetch_data.to_ingest_items(processed, source="import")
    assert len(items) == 1
    assert items[0]["url"] == "https://github.com/example/repo"
    assert items[0]["source"] == "import"
    assert isinstance(items[0]["ts"], int) and items[0]["ts"] > 0
