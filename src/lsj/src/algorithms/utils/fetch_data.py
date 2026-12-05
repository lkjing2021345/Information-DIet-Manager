from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import urllib.parse as urlparse
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

import pandas as pd

from .logger import setup_logger

logger = setup_logger(__name__, log_file="fetch_data.log", console=False)


def get_chrome_history_path() -> Optional[str]:
    if sys.platform == "win32":
        path = os.path.expanduser(r"~\AppData\Local\Google\Chrome\User Data\Default\History")
    elif sys.platform == "darwin":
        path = os.path.expanduser(r"~/Library/Application Support/Google/Chrome/Default/History")
    elif sys.platform == "linux":
        path = os.path.expanduser(r"~/.config/google-chrome/Default/History")
    else:
        return None

    if not os.path.exists(path):
        logger.warning("Default Chrome History file was not found.")
        return None
    return path


def _validate_history_df(_df: Optional[pd.DataFrame]) -> bool:
    if _df is None:
        logger.error("History DataFrame is None")
        return False
    if _df.empty:
        logger.warning("History DataFrame is empty")
        return False
    required_columns = ["url", "title", "visit_count", "last_visit_time"]
    missing_columns = [col for col in required_columns if col not in _df.columns]
    if missing_columns:
        logger.error("History DataFrame is missing required columns")
        return False
    if not pd.api.types.is_numeric_dtype(_df["last_visit_time"]):
        logger.error("Column 'last_visit_time' must have numeric dtype")
        return False
    return True


def safe_extract_history(history_path: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Read a browser History SQLite snapshot via an isolated temporary directory."""
    logger.info("Starting browser history snapshot extraction")
    try:
        original_path = history_path if history_path is not None else get_chrome_history_path()
        if not original_path or not os.path.exists(original_path):
            logger.error("Browser History file is unavailable")
            return None
    except OSError:
        logger.error("Failed to resolve browser History path")
        return None

    df: Optional[pd.DataFrame] = None
    try:
        with tempfile.TemporaryDirectory(prefix="idm-history-") as temp_dir:
            temp_path = os.path.join(temp_dir, "chrome_temp_history.db")
            try:
                shutil.copy2(original_path, temp_path)
            except PermissionError:
                logger.error("Cannot copy History database while browser holds an exclusive lock")
                return None
            except OSError:
                logger.error("Failed to stage temporary History copy")
                return None

            conn: Optional[sqlite3.Connection] = None
            try:
                conn = sqlite3.connect(temp_path)
                query = """
                    SELECT urls.url,
                           urls.title,
                           urls.visit_count,
                           urls.last_visit_time
                    FROM urls
                    WHERE urls.last_visit_time > 0
                """
                df = pd.read_sql_query(query, conn)
                logger.info("Loaded %d history rows", len(df))
            except (sqlite3.Error, pd.errors.DatabaseError):
                logger.error("Failed to query staged History database")
                df = None
            finally:
                if conn is not None:
                    conn.close()
    except OSError:
        logger.error("Temporary directory lifecycle failed during history extraction")
        return None

    if not _validate_history_df(df):
        return None
    return df


def get_local_timezone() -> timezone:
    local_offset_seconds = -time.timezone
    if time.daylight and time.localtime().tm_isdst > 0:
        local_offset_seconds = -time.altzone
    return timezone(timedelta(seconds=local_offset_seconds))


def convert_to_local_time(df: pd.DataFrame, col_name: str = "visit_time") -> pd.DataFrame:
    local_timezone = get_local_timezone()
    if df[col_name].dt.tz is None:
        df[col_name] = df[col_name].dt.tz_localize("UTC")
    else:
        df[col_name] = df[col_name].dt.tz_convert("UTC")
    df[col_name] = df[col_name].dt.tz_convert(local_timezone)
    return df


def process_history(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None

    def parse_webkit_time(microseconds: int | float) -> datetime:
        return datetime(1601, 1, 1) + timedelta(microseconds=microseconds)

    df = df.copy()
    df["visit_time"] = df["last_visit_time"].apply(parse_webkit_time)
    df = convert_to_local_time(df, "visit_time")
    df["domain"] = df["url"].apply(lambda url: urlparse.urlparse(url).netloc)
    df["hour"] = df["visit_time"].dt.hour
    df["ts"] = df["visit_time"].apply(lambda x: int(x.timestamp() * 1000))
    return df


def remove_duplicates(df: Optional[pd.DataFrame], subset=None, keep: str = "last") -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    return df.drop_duplicates(subset=subset, keep=keep)


def filter_by_date_range(df: Optional[pd.DataFrame], start_date=None, end_date=None, days=None) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    if "visit_time" not in df.columns:
        return df

    df = df.copy()
    df["visit_time"] = pd.to_datetime(df["visit_time"], errors="coerce")
    df = df.dropna(subset=["visit_time"])
    if df.empty:
        return df

    tz = df["visit_time"].dt.tz
    current_time = datetime.now(tz)
    min_time = df["visit_time"].min()
    max_time = df["visit_time"].max()

    if days is not None:
        if not isinstance(days, (int, float)) or days <= 0:
            return df
        end_date = current_time
        start_date = current_time - timedelta(days=days)
    else:
        if start_date is not None:
            start_date = pd.to_datetime(start_date, errors="coerce")
        if end_date is not None:
            end_date = pd.to_datetime(end_date, errors="coerce")
        if start_date is not None and pd.isna(start_date):
            return df
        if end_date is not None and pd.isna(end_date):
            return df
        if start_date is not None and start_date.tzinfo is None:
            start_date = start_date.tz_localize(tz)
        if end_date is not None and end_date.tzinfo is None:
            end_date = end_date.tz_localize(tz)

    if start_date and end_date and start_date > end_date:
        return df
    if start_date and start_date > max_time:
        return df.iloc[0:0]
    if end_date and end_date < min_time:
        return df.iloc[0:0]
    if start_date and start_date < min_time:
        start_date = min_time
    if end_date and end_date > max_time:
        end_date = max_time

    if start_date and end_date:
        if isinstance(end_date, datetime) and end_date.hour == 0 and end_date.minute == 0:
            end_date = end_date + timedelta(days=1) - timedelta(seconds=1)
        return df[df["visit_time"].between(start_date, end_date)]
    if start_date:
        return df[df["visit_time"] >= start_date]
    if end_date:
        return df[df["visit_time"] <= end_date]
    return df


def save_as_csv(df: pd.DataFrame, output_path: str, source: Literal["plugin", "import"] = "import") -> str:
    os.makedirs(output_path, exist_ok=True)
    new_df = pd.DataFrame({
        "url": df["url"].tolist(),
        "title": df["title"].tolist(),
        "text": [""] * len(df),
        "ts": df["ts"].tolist(),
        "source": [source] * len(df),
        "lang": [""] * len(df),
        "channel": [""] * len(df),
        "author": [""] * len(df),
        "tags": [""] * len(df),
        "meta": [""] * len(df),
    })
    file_path = os.path.join(output_path, "history_data.csv")
    new_df.to_csv(file_path, index=False)
    logger.info("Saved %d records to CSV export", len(new_df))
    return file_path


def save_as_jsonl(df: pd.DataFrame, output_path: str, source: Literal["plugin", "import"] = "import") -> str:
    os.makedirs(output_path, exist_ok=True)
    file_path = os.path.join(output_path, "history_data.jsonl")
    records = [
        {
            "url": row["url"],
            "title": row["title"],
            "ts": int(row["ts"]),
            "source": source,
        }
        for _, row in df.iterrows()
    ]
    with open(file_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("Saved %d records to JSONL export", len(records))
    return file_path


def to_ingest_items(df: Optional[pd.DataFrame], source: Literal["plugin", "import"] = "import") -> list[dict]:
    if df is None or df.empty:
        return []
    return [
        {
            "url": row["url"],
            "title": row["title"],
            "ts": int(row["ts"]),
            "source": source,
        }
        for _, row in df.iterrows()
    ]


def analyze_and_plot(df: Optional[pd.DataFrame]) -> None:
    if df is None or df.empty:
        return
    import matplotlib.pyplot as plt

    top_domains = df["domain"].value_counts().head(10)
    plt.style.use("ggplot")
    plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    plt.figure(figsize=(12, 6))
    top_domains.plot(kind="bar", color="skyblue")
    plt.title("Top 10 Domains by Visit Count")
    plt.xlabel("Domain")
    plt.ylabel("Visit Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    hourly_activity = df["hour"].value_counts().sort_index()
    plt.figure(figsize=(12, 6))
    hourly_activity.plot(kind="line", marker="o", color="coral")
    plt.title("Hourly Browsing Distribution (24h)")
    plt.xlabel("Hour (0-23)")
    plt.ylabel("Visited Pages")
    plt.xticks(range(0, 24))
    plt.grid(True)
    plt.tight_layout()
    plt.show()
