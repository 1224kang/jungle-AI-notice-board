"""services/vector_store.py 테스트.  pytest tests/test_vector_store.py -v

임베딩 API는 부르지 않는다 (tests/fakes.py의 FakeEmbedder 사용).
"""
import numpy as np
import pytest

from db import posts_repo as repo
from services.vector_store import (
    cosine_similarity,
    from_blob,
    index_posts,
    load_chunks,
    save_chunks,
    to_blob,
)
from tests.fakes import FakeEmbedder


def count_chunks(conn, post_id=None):
    if post_id is None:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    return conn.execute("SELECT COUNT(*) FROM chunks WHERE post_id = ?", (post_id,)).fetchone()[0]


# ---------- to_blob / from_blob (구현 완료, 동작 확인용) ----------

def test_blob_roundtrip():
    v = np.array([0.1, -2.5, 3.0], dtype=np.float32)
    assert np.array_equal(from_blob(to_blob(v)), v)


# ---------- cosine_similarity ----------

def test_cosine_basic_directions():
    q = np.array([1.0, 0.0])
    m = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(cosine_similarity(q, m), [1.0, 0.0, -1.0, 1 / np.sqrt(2)], atol=1e-6)


def test_cosine_ignores_vector_length():
    q = np.array([1.0, 2.0, 3.0])
    m = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    np.testing.assert_allclose(cosine_similarity(q, m), [1.0, 1.0], atol=1e-6)


def test_cosine_zero_vector_is_zero_not_nan():
    q = np.array([1.0, 0.0])
    m = np.array([[0.0, 0.0], [1.0, 0.0]])
    scores = cosine_similarity(q, m)
    assert not np.isnan(scores).any()
    np.testing.assert_allclose(scores, [0.0, 1.0], atol=1e-6)


def test_cosine_empty_matrix():
    assert cosine_similarity(np.array([1.0, 0.0]), np.zeros((0, 2))).shape == (0,)


def test_cosine_equals_dot_for_normalized_vectors():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(5, 16))
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    q = m[0]
    np.testing.assert_allclose(cosine_similarity(q, m), m @ q, atol=1e-6)


# ---------- save_chunks ----------

def _chunks(post_id, n, title="제목"):
    return [
        {"chunk_id": f"{post_id}-{i}", "post_id": post_id, "chunk_idx": i, "title": title, "text": f"내용 {i}"}
        for i in range(n)
    ]


def test_save_and_load(seeded_conn):
    vecs = np.eye(3, 4, dtype=np.float32)
    assert save_chunks(seeded_conn, _chunks(1, 3), vecs, "m1") == 3

    chunks, matrix = load_chunks(seeded_conn, "m1")
    assert [c["chunk_id"] for c in chunks] == ["1-0", "1-1", "1-2"]
    assert matrix.shape == (3, 4)
    np.testing.assert_array_equal(matrix, vecs)


def test_save_replaces_old_chunks_of_same_post(seeded_conn):
    save_chunks(seeded_conn, _chunks(1, 3), np.ones((3, 4)), "m1")
    save_chunks(seeded_conn, _chunks(2, 1), np.ones((1, 4)), "m1")
    save_chunks(seeded_conn, _chunks(1, 2), np.ones((2, 4)), "m1")  # 1번 글 다시 저장

    assert count_chunks(seeded_conn, 1) == 2  # 3개 → 2개로 교체
    assert count_chunks(seeded_conn, 2) == 1  # 다른 글은 그대로


def test_save_length_mismatch(seeded_conn):
    with pytest.raises(ValueError):
        save_chunks(seeded_conn, _chunks(1, 3), np.ones((2, 4)), "m1")


def test_load_filters_by_model(seeded_conn):
    save_chunks(seeded_conn, _chunks(1, 2), np.ones((2, 4)), "m1")
    chunks, matrix = load_chunks(seeded_conn, "other-model")
    assert chunks == [] and matrix.size == 0


# ---------- index_posts ----------

def test_index_all_seed_posts(seeded_conn):
    emb = FakeEmbedder(dim=8)
    n = index_posts(seeded_conn, emb)

    assert n == count_chunks(seeded_conn) >= 35
    chunks, matrix = load_chunks(seeded_conn, emb.model)
    assert len(chunks) == n and matrix.shape == (n, 8)


def test_index_empty_db_does_not_call_api(conn):
    emb = FakeEmbedder()
    assert index_posts(conn, emb) == 0
    assert emb.calls == 0


def test_reindex_one_post_after_comment(seeded_conn):
    emb = FakeEmbedder()
    index_posts(seeded_conn, emb)
    total = count_chunks(seeded_conn)

    repo.add_comment(seeded_conn, 3, "student01", "새 댓글로 내용이 바뀜")
    index_posts(seeded_conn, emb, post_ids=[3])

    texts = [r[0] for r in seeded_conn.execute("SELECT text FROM chunks WHERE post_id = 3")]
    assert any("새 댓글로 내용이 바뀜" in t for t in texts)
    assert count_chunks(seeded_conn) == total  # 다른 글 chunk는 그대로 (짧은 댓글이라 개수 동일)


def test_deleting_post_cascades_chunks(seeded_conn):
    index_posts(seeded_conn, FakeEmbedder(), post_ids=[5])
    seeded_conn.execute("DELETE FROM posts WHERE id = 5")
    assert count_chunks(seeded_conn, 5) == 0
