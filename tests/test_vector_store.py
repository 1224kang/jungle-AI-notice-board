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


# ---------- search (Day 3) ----------
# 2차원 벡터를 손으로 정해 두고 질문 [1, 0]과의 코사인 점수를 예측한다.
#   post 1: chunk0 [1, 0] → 1.0,  chunk1 [0.8, 0.6] → 0.8   (한 글이 chunk 2개)
#   post 2: [0.6, 0.8] → 0.6
#   post 3: [0, 1]     → 0.0
#   post 4: [-1, 0]    → -1.0

from services.vector_store import search  # noqa: E402

QUERY = np.array([1.0, 0.0], dtype=np.float32)


def _chunk(post_id, idx, title="t", text="x"):
    return {"post_id": post_id, "chunk_idx": idx, "title": title, "text": text}


@pytest.fixture
def scored_conn(seeded_conn):
    chunks = [
        _chunk(1, 0, "글1", "글1 앞부분"),
        _chunk(1, 1, "글1", "글1 뒷부분"),
        _chunk(2, 0, "글2", "글2"),
        _chunk(3, 0, "글3", "글3"),
        _chunk(4, 0, "글4", "글4"),
    ]
    vectors = np.array([[1, 0], [0.8, 0.6], [0.6, 0.8], [0, 1], [-1, 0]], dtype=np.float32)
    save_chunks(seeded_conn, chunks, vectors, "fake-embedding")
    seeded_conn.commit()
    return seeded_conn


def test_search_sorted_by_score_desc(scored_conn):
    hits = search(scored_conn, QUERY, "fake-embedding", k=3)
    assert [h["post_id"] for h in hits] == [1, 2, 3]
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    np.testing.assert_allclose(scores, [1.0, 0.6, 0.0], atol=1e-6)


def test_search_result_has_chunk_fields_and_float_score(scored_conn):
    hit = search(scored_conn, QUERY, "fake-embedding", k=1)[0]
    assert {"chunk_id", "post_id", "chunk_idx", "title", "text", "score"} <= hit.keys()
    assert type(hit["score"]) is float  # numpy.float32가 아니라 파이썬 float


def test_search_keeps_best_chunk_per_post(scored_conn):
    hits = search(scored_conn, QUERY, "fake-embedding", k=5)
    post_ids = [h["post_id"] for h in hits]
    assert len(post_ids) == len(set(post_ids)), "같은 게시글이 두 번 나오면 안 됨"
    first = hits[0]
    assert first["post_id"] == 1 and first["chunk_idx"] == 0  # 0.8짜리 chunk1이 아니라 1.0짜리 chunk0
    assert first["text"] == "글1 앞부분"


def test_search_respects_k(scored_conn):
    assert len(search(scored_conn, QUERY, "fake-embedding", k=2)) == 2
    assert len(search(scored_conn, QUERY, "fake-embedding", k=1)) == 1


def test_search_k_larger_than_posts_returns_all_posts(scored_conn):
    hits = search(scored_conn, QUERY, "fake-embedding", k=10)
    assert len(hits) == 4  # chunk는 5개지만 게시글은 4개


def test_search_empty_index(seeded_conn):
    assert search(seeded_conn, QUERY, "fake-embedding", k=3) == []


def test_search_ignores_other_model(scored_conn):
    save_chunks(scored_conn, [_chunk(5, 0, "다른 모델")], np.array([[1, 0]], dtype=np.float32), "other-model")
    hits = search(scored_conn, QUERY, "fake-embedding", k=10)
    assert 5 not in [h["post_id"] for h in hits]
    assert search(scored_conn, QUERY, "unknown-model", k=3) == []


# ---------- 개선 2: 게시글당 chunk 여러 개 (max_per_post) ----------
# scored_conn 점수: 글1 chunk0 1.0, 글1 chunk1 0.8, 글2 0.6, 글3 0.0, 글4 -1.0

def test_search_max_per_post_allows_two_chunks_of_same_post(scored_conn):
    hits = search(scored_conn, QUERY, "fake-embedding", k=5, max_per_post=2)
    assert [(h["post_id"], h["chunk_idx"]) for h in hits] == [(1, 0), (1, 1), (2, 0), (3, 0), (4, 0)]


def test_search_k_counts_chunks_not_posts(scored_conn):
    hits = search(scored_conn, QUERY, "fake-embedding", k=2, max_per_post=2)
    assert [(h["post_id"], h["chunk_idx"]) for h in hits] == [(1, 0), (1, 1)]  # 2자리 모두 글1


def test_search_max_per_post_still_sorted_by_score(scored_conn):
    hits = search(scored_conn, QUERY, "fake-embedding", k=3, max_per_post=2)
    np.testing.assert_allclose([h["score"] for h in hits], [1.0, 0.8, 0.6], atol=1e-6)


def test_search_max_per_post_limits_count(seeded_conn):
    chunks = [_chunk(1, i, "긴 글") for i in range(3)] + [_chunk(2, 0, "짧은 글")]
    vectors = np.array([[1, 0], [0.9, 0.1], [0.8, 0.2], [0.5, 0.5]], dtype=np.float32)
    save_chunks(seeded_conn, chunks, vectors, "fake-embedding")
    hits = search(seeded_conn, QUERY, "fake-embedding", k=4, max_per_post=2)
    assert [h["post_id"] for h in hits] == [1, 1, 2]  # 글1 chunk2는 3번째라 탈락
    assert [h["chunk_idx"] for h in hits[:2]] == [0, 1]


def test_search_max_per_post_larger_than_chunks(scored_conn):
    hits = search(scored_conn, QUERY, "fake-embedding", k=10, max_per_post=5)
    assert len(hits) == 5  # chunk가 5개뿐
