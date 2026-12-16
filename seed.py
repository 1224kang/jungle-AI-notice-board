"""DB를 새로 만들고 seed 글을 넣는다.

    python seed.py          # forum.db를 지우고 다시 채움(작성한 글도 사라짐)
    python seed.py --add    # 지우지 않고, 아직 없는 seed 글만 뒤에 추가(작성한 글 유지)

app.py는 DB 파일이 없을 때만 이 seed()를 자동으로 부른다.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import db
from seed_data import SEED_POSTS

FMT = "%Y-%m-%d %H:%M:%S"


def insert_posts(conn, posts):
    """seed 글 목록을 태그·댓글과 함께 DB에 넣는다."""
    for p in posts:
        post_id = db.create_post(
            p["title"], p["body"], p["author"], p["tags"],
            created_at=p["created_at"], conn=conn,
        )
        # 댓글 시각: 글 작성 40분 뒤부터 40분 간격
        base = datetime.strptime(p["created_at"], FMT)
        for i, (author, body) in enumerate(p["comments"], start=1):
            db.create_comment(
                post_id, author, body,
                created_at=(base + timedelta(minutes=40 * i)).strftime(FMT), conn=conn,
            )


def seed(database):
    """DB를 비우고 seed 글 전체를 넣는다. 넣은 글 수를 돌려준다."""
    conn = db.connect(database)
    try:
        # 글마다 디스크 기록을 기다리면 100개에 몇 초가 걸린다. 처음부터 다시 만들 수 있는 DB라 기다리지 않는다.
        conn.execute("PRAGMA synchronous = OFF")
        db.init_db(conn)  # 테이블을 지우고 다시 만든다
        insert_posts(conn, SEED_POSTS)
    finally:
        conn.close()
    return len(SEED_POSTS)


def add_missing(database):
    """기존 글을 그대로 두고, 같은 제목이 없는 seed 글만 추가한다. 추가한 글 수를 돌려준다."""
    conn = db.connect(database)
    try:
        existing = {r["title"] for r in conn.execute("SELECT title FROM posts")}
        missing = [p for p in SEED_POSTS if p["title"] not in existing]
        insert_posts(conn, missing)
    finally:
        conn.close()
    return len(missing)


if __name__ == "__main__":
    args = sys.argv[1:]
    add = "--add" in args
    paths = [a for a in args if a != "--add"]
    target = paths[0] if paths else str(Path(__file__).with_name("forum.db"))
    n = add_missing(target) if add else seed(target)
    print(f"{target}: seed 글 {n}개를 넣었어.")
