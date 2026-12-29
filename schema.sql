-- Schema for the cited legal research assistant.
--
-- The corpus tables are Day 1/2.  Day 3 wires the user and research tables:
-- a thread belongs to one user, saved answers keep their answers row, and
-- pins keep a stable (document short name, section number) key so a
-- re-ingest that changes row ids does not lose them.  app/migrate.py upgrades
-- databases created before these columns existed.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY,
    slug        TEXT NOT NULL UNIQUE,
    title       TEXT NOT NULL,
    short_name  TEXT NOT NULL,
    doc_type    TEXT NOT NULL CHECK (doc_type IN ('act', 'rules')),
    year        INTEGER NOT NULL,
    source_url  TEXT,
    source_note TEXT,
    pdf_path    TEXT NOT NULL,
    page_start  INTEGER NOT NULL,
    page_end    INTEGER NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sections (
    id           INTEGER PRIMARY KEY,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    number       TEXT NOT NULL,
    heading      TEXT NOT NULL,
    body         TEXT NOT NULL,
    parent       TEXT,
    ordinal      INTEGER NOT NULL,
    kind         TEXT NOT NULL CHECK (kind IN ('section', 'schedule')),
    content_hash TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at   TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (document_id, number)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    section_id  INTEGER NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
    ordinal     INTEGER NOT NULL,
    text        TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    embedding   BLOB NOT NULL,
    UNIQUE (section_id, ordinal)
);

CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS threads (
    id         INTEGER PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    reference  TEXT,
    notes      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS thread_messages (
    id         INTEGER PRIMARY KEY,
    thread_id  INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    answer_id  INTEGER REFERENCES answers(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- section_id is a convenience pointer.  document_short_name + section_number
-- is the stable key used after a re-ingest replaces section rows.
CREATE TABLE IF NOT EXISTS pinned_sections (
    id                  INTEGER PRIMARY KEY,
    thread_id           INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    user_id             INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    section_id          INTEGER REFERENCES sections(id) ON DELETE SET NULL,
    document_short_name TEXT NOT NULL,
    section_number      TEXT NOT NULL,
    note                TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (thread_id, document_short_name, section_number)
);

CREATE TABLE IF NOT EXISTS answers (
    id             INTEGER PRIMARY KEY,
    user_id        INTEGER REFERENCES users(id) ON DELETE SET NULL,
    thread_id      INTEGER REFERENCES threads(id) ON DELETE SET NULL,
    question       TEXT NOT NULL,
    answer         TEXT,
    supported      INTEGER NOT NULL CHECK (supported IN (0, 1)),
    refusal_reason TEXT,
    refusal_code   TEXT,
    citations_json TEXT NOT NULL DEFAULT '[]',
    retrieved_json TEXT NOT NULL DEFAULT '[]',
    model          TEXT,
    latency_ms     INTEGER,
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS usage_log (
    id               INTEGER PRIMARY KEY,
    user_id          INTEGER REFERENCES users(id) ON DELETE SET NULL,
    answer_id        INTEGER REFERENCES answers(id) ON DELETE SET NULL,
    event            TEXT NOT NULL,
    question_length  INTEGER,
    supported        INTEGER CHECK (supported IN (0, 1)),
    refusal_code     TEXT,
    refusal_reason   TEXT,
    latency_ms       INTEGER,
    model            TEXT,
    detail           TEXT,
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id            INTEGER PRIMARY KEY,
    user_id       INTEGER REFERENCES users(id) ON DELETE SET NULL,
    mode          TEXT NOT NULL CHECK (mode IN ('retrieval', 'full')),
    model         TEXT,
    settings_json TEXT NOT NULL,
    metrics_json  TEXT NOT NULL,
    results_json  TEXT NOT NULL,
    total         INTEGER NOT NULL,
    completed     INTEGER NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('completed', 'cancelled', 'failed')),
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at   TEXT
);

CREATE TABLE IF NOT EXISTS brain_clauses (
    id          INTEGER PRIMARY KEY,
    section_id  INTEGER NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
    ordinal     INTEGER NOT NULL,
    clause_text TEXT NOT NULL,
    embedding   BLOB NOT NULL,
    model_name  TEXT NOT NULL,
    UNIQUE (section_id, ordinal)
);

CREATE TABLE IF NOT EXISTS brain_cache (
    id              INTEGER PRIMARY KEY,
    question_norm   TEXT NOT NULL,
    question_raw    TEXT NOT NULL,
    embedding       BLOB NOT NULL,
    answer          TEXT NOT NULL,
    citations_json  TEXT NOT NULL,
    corpus_sig      TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    hit_count       INTEGER NOT NULL DEFAULT 1,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (question_norm, corpus_sig, embedding_model)
);

CREATE INDEX IF NOT EXISTS idx_sections_document ON sections(document_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks(section_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_threads_user ON threads(user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON thread_messages(thread_id, id);
CREATE INDEX IF NOT EXISTS idx_answers_created ON answers(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_answers_thread ON answers(thread_id, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_created ON usage_log(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_eval_runs_user ON eval_runs(user_id, created_at DESC);

-- Full-text index over the citable unit.  External-content FTS keeps the
-- index in step with normal INSERT/UPDATE/DELETE statements on sections.
CREATE VIRTUAL TABLE IF NOT EXISTS sections_fts USING fts5(
    heading,
    body,
    content = 'sections',
    content_rowid = 'id',
    tokenize = 'porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS sections_fts_insert AFTER INSERT ON sections BEGIN
    INSERT INTO sections_fts(rowid, heading, body)
    VALUES (new.id, new.heading, new.body);
END;

CREATE TRIGGER IF NOT EXISTS sections_fts_delete AFTER DELETE ON sections BEGIN
    INSERT INTO sections_fts(sections_fts, rowid, heading, body)
    VALUES ('delete', old.id, old.heading, old.body);
END;

CREATE TRIGGER IF NOT EXISTS sections_fts_update AFTER UPDATE ON sections BEGIN
    INSERT INTO sections_fts(sections_fts, rowid, heading, body)
    VALUES ('delete', old.id, old.heading, old.body);
    INSERT INTO sections_fts(rowid, heading, body)
    VALUES (new.id, new.heading, new.body);
END;
