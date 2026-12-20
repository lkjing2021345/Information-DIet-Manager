-- SQLite schema for Information Diet Manager

CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT,
    ts INTEGER NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('plugin', 'import')),

    lang TEXT,
    channel TEXT,
    author TEXT,
    tags TEXT,  -- JSON array
    meta TEXT,  -- JSON object

    url_hash TEXT,      -- hash of normalized url
    content_hash TEXT,  -- hash of normalized title + text
    created_at INTEGER NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_items_url_hash
ON items (url_hash);

CREATE INDEX IF NOT EXISTS idx_items_content_hash
ON items (content_hash);

CREATE INDEX IF NOT EXISTS idx_items_ts
ON items (ts);

CREATE INDEX IF NOT EXISTS idx_items_channel
ON items (channel);

-- Additive migration for consistent drawer pagination. New rows can be kept
-- outside a cursor's maximum ID; destructive changes must invalidate it.
CREATE TABLE IF NOT EXISTS items_revision (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    database_id TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO items_revision (singleton, database_id, revision)
VALUES (1, lower(hex(randomblob(16))), 0);
CREATE TRIGGER IF NOT EXISTS items_revision_delete AFTER DELETE ON items
BEGIN
    UPDATE items_revision SET revision = revision + 1 WHERE singleton = 1;
END;
CREATE TRIGGER IF NOT EXISTS items_revision_update AFTER UPDATE ON items
BEGIN
    UPDATE items_revision SET revision = revision + 1 WHERE singleton = 1;
END;

-- Embeddings (optional for MVP; can store vector blob or file path)
CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL UNIQUE,
    vector BLOB,
    vector_path TEXT,
    model TEXT,
    dim INTEGER,
    created_at INTEGER NOT NULL,
    FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
);

-- Daily aggregated stats (store analysis results to avoid recompute)
CREATE TABLE IF NOT EXISTS stats_daily (
    day TEXT PRIMARY KEY, -- YYYY-MM-DD
    total_count INTEGER NOT NULL,
    channel_counts TEXT,  -- JSON object
    repeat_ratio REAL,    -- duplicates/total by content_hash
    negative_ratio REAL,  -- placeholder for sentiment
    avg_sentiment REAL,   -- placeholder for sentiment
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

-- Analysis run history (store every analyze result payload)
CREATE TABLE IF NOT EXISTS analysis_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    total_count INTEGER NOT NULL,
    channel_counts TEXT,  -- JSON object
    repeat_ratio REAL,
    negative_ratio REAL,
    avg_sentiment REAL,
    payload TEXT NOT NULL, -- JSON payload returned by API
    cached INTEGER NOT NULL DEFAULT 0,
    item_max_created_at INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_analysis_runs_day
ON analysis_runs (day);

-- Analysis job state machine for API orchestration
CREATE TABLE IF NOT EXISTS analysis_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT NOT NULL, -- queued/running/completed/failed
    input_hash TEXT NOT NULL,
    day TEXT NOT NULL,
    from_ts INTEGER,
    to_ts INTEGER,
    limit_rows INTEGER,
    item_max_created_at INTEGER NOT NULL DEFAULT 0,
    input_count INTEGER NOT NULL DEFAULT 0,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER,
    error TEXT,
    result_payload TEXT,
    metrics_json TEXT,
    started_at INTEGER,
    finished_at INTEGER,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_analysis_jobs_status
ON analysis_jobs (status);

CREATE INDEX IF NOT EXISTS idx_analysis_jobs_input_hash
ON analysis_jobs (input_hash, item_max_created_at, status);

-- Per-visit attention telemetry (revisits, active visible reading duration, scroll depth)
CREATE TABLE IF NOT EXISTS page_visits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL,
    visited_at INTEGER NOT NULL,
    active_dwell_ms INTEGER NOT NULL DEFAULT 0 CHECK (active_dwell_ms >= 0 AND active_dwell_ms <= 86400000),
    max_scroll_pct INTEGER CHECK (max_scroll_pct IS NULL OR (max_scroll_pct >= 0 AND max_scroll_pct <= 100)),
    source TEXT NOT NULL DEFAULT 'plugin' CHECK (source IN ('plugin', 'import')),
    created_at INTEGER NOT NULL,
    FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_page_visits_idempotent
ON page_visits (item_id, visited_at);

CREATE INDEX IF NOT EXISTS idx_page_visits_item_id
ON page_visits (item_id);

CREATE INDEX IF NOT EXISTS idx_page_visits_visited_at
ON page_visits (visited_at);
