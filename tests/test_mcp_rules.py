"""입력 검증 규칙과 태그 가중 투표 테스트. 실행: python -m pytest tests/test_mcp_rules.py -q

- mcp_server.py: check_text, check_post_id, check_k  (입력 검증)
- rag.py: vote_tags                                   (태그 가중 투표)
"""
import pytest

import mcp_server
import rag
from mcp_server import InvalidInput, check_k, check_post_id, check_text


# ---------- check_text ----------

def test_check_text_strips():
    assert check_text("  fork 질문 ", "query", 500) == "fork 질문"


def test_check_text_length_limit_is_inclusive():
    assert check_text("a" * 500, "query", 500) == "a" * 500
    # 공백을 지운 뒤 길이로 잰다
    assert check_text("  " + "a" * 500 + "  ", "query", 500) == "a" * 500


@pytest.mark.parametrize("value", ["", "   ", "\n\t", "a" * 501, 123, None, ["fork"]])
def test_check_text_rejects(value):
    with pytest.raises(InvalidInput) as e:
        check_text(value, "query", 500)
    assert "query" in str(e.value)  # 어느 인자가 문제인지 메시지에 있어야 Agent가 고친다


# ---------- check_post_id ----------

def test_check_post_id_ok():
    assert check_post_id(9) == 9
    assert check_post_id(1) == 1


@pytest.mark.parametrize("value", [0, -3, True, False, "9", 9.0, None])
def test_check_post_id_rejects(value):
    with pytest.raises(InvalidInput):
        check_post_id(value)


# ---------- check_k ----------

def test_check_k_ok_and_bounds_inclusive():
    assert check_k(4, "k", 10) == 4
    assert check_k(1, "k", 10) == 1
    assert check_k(10, "k", 10) == 10


@pytest.mark.parametrize("value", [0, 11, -1, True, 2.5, "3", None])
def test_check_k_rejects(value):
    with pytest.raises(InvalidInput) as e:
        check_k(value, "max_tags", 10)
    assert "max_tags" in str(e.value)


# ---------- 검증이 tool 응답으로 이어지는지 ----------

def test_invalid_input_becomes_error_response(mcp_db, fake_llm):
    res = mcp_server.search_posts(query="   ")
    assert res["ok"] is False and res["error"]["code"] == "invalid_input"
    assert mcp_server.get_post(post_id=0)["error"]["code"] == "invalid_input"
    assert mcp_server.search_posts(query="fork", k=99)["error"]["code"] == "invalid_input"
    # 검증에서 막히면 LLM을 부르지 않는다(무료 티어 호출 절약)
    assert fake_llm.embed_calls == [] and fake_llm.generate_calls == []


def test_valid_input_reaches_tool(mcp_db):
    res = mcp_server.get_post(post_id=9)
    assert res["ok"] is True and res["data"]["id"] == 9


# ---------- vote_tags ----------

NEIGHBORS = [
    {"post_id": 3, "score": 0.9, "tags": ["pintos", "thread"]},
    {"post_id": 17, "score": 0.8, "tags": ["pintos", "alarm"]},
    {"post_id": 5, "score": 0.6, "tags": ["thread"]},
]


def test_vote_tags_weighted_sum_and_order():
    votes = rag.vote_tags(NEIGHBORS, 3)
    assert [t for t, _ in votes] == ["pintos", "thread", "alarm"]
    assert [w for _, w in votes] == pytest.approx([1.7, 1.5, 0.8])


def test_vote_tags_max_tags():
    votes = rag.vote_tags(NEIGHBORS, 1)
    assert len(votes) == 1 and votes[0][0] == "pintos"


def test_vote_tags_empty():
    assert rag.vote_tags([], 3) == []


def test_vote_tags_tie_breaks_by_name():
    assert rag.vote_tags([{"post_id": 1, "score": 0.5, "tags": ["b", "a"]}], 3) == [("a", 0.5), ("b", 0.5)]


def test_vote_tags_weight_beats_count():
    # malloc: 2표지만 점수합 1.85 / c: 3표지만 점수합 1.83 → 점수합이 큰 malloc이 먼저
    neighbors = [
        {"post_id": 1, "score": 0.95, "tags": ["malloc"]},
        {"post_id": 2, "score": 0.90, "tags": ["malloc"]},
        {"post_id": 3, "score": 0.62, "tags": ["c"]},
        {"post_id": 4, "score": 0.61, "tags": ["c"]},
        {"post_id": 5, "score": 0.60, "tags": ["c"]},
    ]
    assert [t for t, _ in rag.vote_tags(neighbors, 2)] == ["malloc", "c"]


def test_suggest_tags_end_to_end(mcp_db, fake_llm):
    res = mcp_server.suggest_tags(text="alarm priority 테스트가 실패해요")
    assert res["ok"] is True
    tags = [s["tag"] for s in res["data"]["suggestions"]]
    assert tags[0] == "pintos"  # 이웃 #3, #17, #29가 모두 pintos
    assert len(tags) <= rag.MAX_SUGGESTED_TAGS
    weights = [s["weight"] for s in res["data"]["suggestions"]]
    assert weights == sorted(weights, reverse=True)


# ---------- 이웃 조건(절대 점수 + lift) ----------

def test_is_neighbor_needs_both_score_and_lift():
    ok = {"score": 0.80, "lift": 0.20}
    flat = {"score": 0.67, "lift": 0.04}   # 일반 문장: 점수는 넘지만 평소보다 안 튐
    low = {"score": 0.60, "lift": 0.20}    # 튀긴 하지만 절대 점수 미달
    assert rag.is_neighbor(ok, 0.65, 30)
    assert not rag.is_neighbor(flat, 0.65, 30)
    assert not rag.is_neighbor(low, 0.65, 30)


def test_is_neighbor_ignores_lift_when_few_posts():
    assert rag.is_neighbor({"score": 0.67, "lift": 0.0}, 0.65, rag.LIFT_MIN_POSTS - 1)


def test_nearest_posts_adds_lift(mcp_db, fake_llm):
    with mcp_server.open_db() as conn:
        found = rag.nearest_posts(conn, "alarm priority", 3)
    assert all("lift" in n for n in found)
    assert found[0]["lift"] > 0  # 1등은 중앙값보다 높다
