"""SQLite 연결과 스키마 관리.

테이블 구조: posts / comments / tags / post_tags (게시글-태그 N:M)
          chunks (Day 2, RAG용 chunk + 임베딩 벡터)
          tool_calls (Day 4, MCP tool 호출 로그)
          agent_runs (Day 5, Agent 실행 로그)
"""
import sqlite3
from pathlib import Path

from flask import current_app, g

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    body        TEXT NOT NULL,
    author      TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS comments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id     INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author      TEXT NOT NULL,
    body        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tags (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name  TEXT NOT NULL UNIQUE COLLATE NOCASE
);

CREATE TABLE IF NOT EXISTS post_tags (
    post_id  INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    tag_id   INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    PRIMARY KEY (post_id, tag_id)
);

-- Day 2: 게시글을 자른 chunk와 그 임베딩 벡터
-- embedding: numpy float32 배열을 bytes로 저장 (vector_store.to_blob / from_blob)
-- model: 어떤 임베딩 모델로 만든 벡터인지. 질문과 다른 모델이면 비교하면 안 됨
CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id    INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    chunk_idx  INTEGER NOT NULL,
    title      TEXT NOT NULL,
    text       TEXT NOT NULL,
    embedding  BLOB NOT NULL,
    model      TEXT NOT NULL,
    UNIQUE (post_id, chunk_idx)
);

-- Day 4: tool 호출 로그. 성공·실패와 상관없이 call_tool이 한 번 부를 때마다 한 행
-- args: 검증 전 받은 인자 그대로(JSON 문자열) → 잘못된 인자로 실패한 호출도 무엇이 들어왔는지 남는다
-- run_id: Day 5 Agent 실행 ID. 테스트·스크립트에서 직접 부르면 NULL
CREATE TABLE IF NOT EXISTS tool_calls (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT,
    tool         TEXT NOT NULL,
    args         TEXT NOT NULL,
    ok           INTEGER NOT NULL,
    error_code   TEXT,
    duration_ms  INTEGER NOT NULL,
    created_at   TEXT NOT NULL
);

-- Day 5: Agent 실행 로그. 한 번 실행할 때마다 한 행, 각 tool 호출은 tool_calls.run_id로 연결
-- steps: [{"step", "thought", "tool", "args", "ok", "summary"}] JSON
CREATE TABLE IF NOT EXISTS agent_runs (
    id           TEXT PRIMARY KEY,
    request      TEXT NOT NULL,
    type         TEXT NOT NULL,
    status       TEXT NOT NULL,
    steps        TEXT NOT NULL,
    tools_used   TEXT NOT NULL,
    answer       TEXT NOT NULL,
    duration_ms  INTEGER NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_comments_post_id ON comments(post_id);
CREATE INDEX IF NOT EXISTS idx_chunks_post_id ON chunks(post_id);
CREATE INDEX IF NOT EXISTS idx_posts_created_at ON posts(created_at);
"""

DROP_ALL = """
DROP TABLE IF EXISTS agent_runs;
DROP TABLE IF EXISTS tool_calls;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS post_tags;
DROP TABLE IF EXISTS tags;
DROP TABLE IF EXISTS comments;
DROP TABLE IF EXISTS posts;
"""


def connect(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection, reset: bool = False) -> None:
    if reset:
        conn.executescript(DROP_ALL)
    conn.executescript(SCHEMA)


def get_db() -> sqlite3.Connection:
    """요청마다 하나의 연결을 쓰고, 요청이 끝나면 close_db가 닫는다."""
    if "db" not in g:
        g.db = connect(current_app.config["DATABASE"])
    return g.db


def close_db(_exc=None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()
