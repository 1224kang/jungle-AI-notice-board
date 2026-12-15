"""게시글/댓글 DB 접근 (Spring의 Repository 역할).

커밋은 호출하는 쪽(route, seed 스크립트)에서 한다.
Day 4의 MCP tool도 이 함수들을 재사용할 예정이다.
"""
import sqlite3
from datetime import datetime


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _tags_by_post(conn: sqlite3.Connection, post_ids: list[int]) -> dict[int, list[str]]:
    result: dict[int, list[str]] = {pid: [] for pid in post_ids}
    if not post_ids:
        return result
    placeholders = ",".join("?" * len(post_ids))
    rows = conn.execute(
        f"""
        SELECT pt.post_id, t.name
        FROM post_tags pt JOIN tags t ON t.id = pt.tag_id
        WHERE pt.post_id IN ({placeholders})
        ORDER BY pt.rowid
        """,
        post_ids,
    ).fetchall()
    for row in rows:
        result[row["post_id"]].append(row["name"])
    return result


def list_posts(
    conn: sqlite3.Connection,
    tag: str | None = None,
    q: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """게시글 목록. 모든 조건은 선택이고 AND로 묶인다.

    since / until: "YYYY-MM-DD". until은 그날 하루 전체를 포함한다. (Day 4 search_posts tool용)
    limit: 최신순으로 앞에서 몇 개까지
    """
    where, params = [], []
    if tag:
        where.append(
            "EXISTS (SELECT 1 FROM post_tags pt JOIN tags t ON t.id = pt.tag_id "
            "WHERE pt.post_id = p.id AND t.name = ?)"
        )
        params.append(tag)
    if q:
        where.append("(p.title LIKE ? OR p.body LIKE ?)")
        params += [f"%{q}%", f"%{q}%"]
    if since:
        where.append("p.created_at >= ?")
        params.append(since)
    if until:
        # created_at은 "2026-12-07T09:30:00" 문자열. until 날짜의 다음 날 0시 전까지를 포함
        where.append("p.created_at < date(?, '+1 day')")
        params.append(until)

    sql = """
        SELECT p.id, p.title, p.author, p.created_at,
               (SELECT COUNT(*) FROM comments c WHERE c.post_id = p.id) AS comment_count
        FROM posts p
    """
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY p.created_at DESC, p.id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)

    posts = [dict(row) for row in conn.execute(sql, params).fetchall()]
    tags = _tags_by_post(conn, [p["id"] for p in posts])
    for p in posts:
        p["tags"] = tags[p["id"]]
    return posts


def get_post(conn: sqlite3.Connection, post_id: int) -> dict | None:
    row = conn.execute(
        "SELECT id, title, body, author, created_at FROM posts WHERE id = ?", (post_id,)
    ).fetchone()
    if row is None:
        return None
    post = dict(row)
    post["tags"] = _tags_by_post(conn, [post_id])[post_id]
    post["comments"] = [
        dict(c)
        for c in conn.execute(
            "SELECT id, author, body, created_at FROM comments WHERE post_id = ? ORDER BY created_at, id",
            (post_id,),
        ).fetchall()
    ]
    return post


def post_exists(conn: sqlite3.Connection, post_id: int) -> bool:
    return conn.execute("SELECT 1 FROM posts WHERE id = ?", (post_id,)).fetchone() is not None


def create_post(
    conn: sqlite3.Connection,
    title: str,
    body: str,
    author: str,
    tags: list[str],
    created_at: str | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO posts (title, body, author, created_at) VALUES (?, ?, ?, ?)",
        (title, body, author, created_at or _now()),
    )
    post_id = cur.lastrowid
    for name in tags:
        conn.execute("INSERT OR IGNORE INTO tags (name) VALUES (?)", (name,))
        tag_id = conn.execute("SELECT id FROM tags WHERE name = ?", (name,)).fetchone()["id"]
        conn.execute(
            "INSERT OR IGNORE INTO post_tags (post_id, tag_id) VALUES (?, ?)", (post_id, tag_id)
        )
    return post_id


def add_comment(
    conn: sqlite3.Connection,
    post_id: int,
    author: str,
    body: str,
    created_at: str | None = None,
) -> dict:
    created_at = created_at or _now()
    cur = conn.execute(
        "INSERT INTO comments (post_id, author, body, created_at) VALUES (?, ?, ?, ?)",
        (post_id, author, body, created_at),
    )
    return {"id": cur.lastrowid, "author": author, "body": body, "created_at": created_at}
