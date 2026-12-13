import pytest

from db.database import connect, init_db
from seed import insert_posts, load_seed


@pytest.fixture
def conn(tmp_path):
    """빈 DB 연결 (스키마만 있음)."""
    c = connect(tmp_path / "rag.db")
    init_db(c)
    yield c
    c.close()


@pytest.fixture
def seeded_conn(conn):
    """seed/posts.json 35개 게시글이 들어 있는 DB 연결."""
    insert_posts(conn, load_seed())
    conn.commit()
    return conn
