"""services/rag_docs.py 테스트.  pytest tests/test_rag_docs.py -v"""
import pytest

from db import posts_repo as repo
from services.rag_docs import build_chunks, chunk_text, post_to_document

POST = {
    "id": 24,
    "title": "RAG에서 chunk size는 어떻게 정하나요?",
    "body": "500자로 자를지 1000자로 자를지 고민입니다.",
    "author": "student07",
    "created_at": "2026-12-08T10:00:00",
    "tags": ["RAG", "임베딩"],
    "comments": [
        {"id": 1, "author": "student02", "body": "overlap은 10~20%로 두세요.", "created_at": "2026-12-08T11:00:00"},
        {"id": 2, "author": "student05", "body": "데이터 길이 분포부터 보세요.", "created_at": "2026-12-08T12:00:00"},
    ],
}


# ---------- post_to_document ----------

def test_document_contains_title_tags_body_comments():
    doc = post_to_document(POST)
    assert POST["title"] in doc
    assert "RAG" in doc and "임베딩" in doc
    assert POST["body"] in doc
    for c in POST["comments"]:
        assert c["body"] in doc


def test_document_excludes_author_and_date():
    doc = post_to_document(POST)
    for name in ("student07", "student02", "student05"):
        assert name not in doc
    assert "2026-12-08" not in doc


def test_document_title_comes_before_body():
    doc = post_to_document(POST)
    assert doc.index(POST["title"]) < doc.index(POST["body"])


def test_document_without_tags_and_comments():
    post = {**POST, "tags": [], "comments": []}
    doc = post_to_document(post)
    assert POST["title"] in doc and POST["body"] in doc
    assert "댓글" not in doc  # 댓글이 없으면 댓글 구역도 생략


# ---------- chunk_text ----------

def test_chunk_empty_text():
    assert chunk_text("", 500, 100) == []
    assert chunk_text("   \n ", 500, 100) == []


def test_chunk_short_text_is_not_split():
    assert chunk_text("짧은 글", 500, 100) == ["짧은 글"]
    exact = "가" * 500
    assert chunk_text(exact, 500, 100) == [exact]


def test_chunk_1000_chars_example():
    text = "".join(str(i % 10) for i in range(1000))
    chunks = chunk_text(text, 500, 100)
    assert chunks == [text[0:500], text[400:900], text[800:1000]]


@pytest.mark.parametrize("length", [501, 777, 1044, 2500])
@pytest.mark.parametrize("size,overlap", [(500, 100), (300, 50), (200, 0)])
def test_chunk_rules(length, size, overlap):
    text = "".join(chr(0xAC00 + i % 500) for i in range(length))
    chunks = chunk_text(text, size, overlap)

    assert len(chunks) >= 2
    assert all(len(c) <= size for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        if overlap:
            assert a[-overlap:] == b[:overlap]
    # 겹친 부분을 빼고 이어 붙이면 원문이 그대로 나와야 한다 (유실·중복 없음)
    rebuilt = chunks[0] + "".join(c[overlap:] for c in chunks[1:])
    assert rebuilt == text


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 150)])
def test_chunk_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("아무 글", size, overlap)


# ---------- build_chunks ----------

def test_build_chunks_on_empty_db(conn):
    assert build_chunks(conn) == []


def test_build_chunks_covers_every_seed_post(seeded_conn):
    chunks = build_chunks(seeded_conn, size=500, overlap=100)
    post_ids = [r["id"] for r in seeded_conn.execute("SELECT id FROM posts")]

    assert {c["post_id"] for c in chunks} == set(post_ids)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)  # chunk_id 유일
    for c in chunks:
        assert set(c) == {"chunk_id", "post_id", "chunk_idx", "title", "text"}
        assert c["chunk_id"] == f"{c['post_id']}-{c['chunk_idx']}"
        assert 0 < len(c["text"]) <= 500


def test_build_chunks_order_and_metadata(seeded_conn):
    chunks = build_chunks(seeded_conn, size=500, overlap=100)
    keys = [(c["post_id"], c["chunk_idx"]) for c in chunks]
    assert keys == sorted(keys)

    post = repo.get_post(seeded_conn, 19)
    mine = [c for c in chunks if c["post_id"] == 19]
    assert [c["chunk_idx"] for c in mine] == list(range(len(mine)))
    assert all(c["title"] == post["title"] for c in mine)


def test_long_retrospectives_are_split(seeded_conn):
    """본문이 500자를 넘는 긴 회고글(19, 21, 34번)은 여러 chunk로 나뉜다."""
    chunks = build_chunks(seeded_conn, size=500, overlap=100)
    for post_id in (19, 21, 34):
        assert sum(c["post_id"] == post_id for c in chunks) >= 2


def test_build_chunks_only_given_posts(seeded_conn):
    chunks = build_chunks(seeded_conn, post_ids=[3, 19])
    assert {c["post_id"] for c in chunks} == {3, 19}


def test_new_comment_appears_in_chunks(seeded_conn):
    repo.add_comment(seeded_conn, 3, "student01", "새로 달린 댓글: 문맥 교환 비용 정리")
    text = " ".join(c["text"] for c in build_chunks(seeded_conn, post_ids=[3]))
    assert "새로 달린 댓글" in text
