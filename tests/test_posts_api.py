import json
from pathlib import Path

import pytest

from app import create_app

SEED_FILE = Path(__file__).resolve().parent.parent / "seed" / "posts.json"


@pytest.fixture
def client(tmp_path):
    app = create_app({"DATABASE": str(tmp_path / "test.db"), "TESTING": True})
    return app.test_client()


def make_post(client, **overrides):
    payload = {
        "title": "프로세스와 스레드 차이",
        "body": "문맥 교환 비용이 헷갈립니다.",
        "author": "student01",
        "tags": ["운영체제", "스레드"],
    }
    payload.update(overrides)
    return client.post("/api/posts", json=payload)


def test_seed_has_at_least_30_posts():
    posts = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    assert len(posts) >= 30
    for p in posts:
        assert {"title", "body", "author", "tags", "created_at", "comments"} <= p.keys()


def test_list_empty(client):
    res = client.get("/api/posts")
    assert res.status_code == 200
    assert res.get_json() == {"count": 0, "posts": []}


def test_create_and_get_post(client):
    res = make_post(client, tags=["운영체제", " #스레드 ", "운영체제", ""])
    assert res.status_code == 201
    post = res.get_json()
    assert post["tags"] == ["운영체제", "스레드"]  # 공백·#·중복·빈 값 정리
    assert post["comments"] == []

    detail = client.get(f"/api/posts/{post['id']}").get_json()
    assert detail["title"] == "프로세스와 스레드 차이"


def test_list_filters_by_tag_and_query(client):
    make_post(client, title="TCP 질문", tags=["네트워크"])
    make_post(client, title="스레드 질문", tags=["운영체제"])

    by_tag = client.get("/api/posts?tag=네트워크").get_json()
    assert [p["title"] for p in by_tag["posts"]] == ["TCP 질문"]

    by_q = client.get("/api/posts?q=스레드").get_json()
    assert [p["title"] for p in by_q["posts"]] == ["스레드 질문"]


def test_create_post_validation_error(client):
    res = make_post(client, title="   ", tags=["x" * 31])
    assert res.status_code == 400
    error = res.get_json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    fields = {d["field"] for d in error["details"]}
    assert {"title", "tags"} <= fields


def test_create_post_rejects_non_json(client):
    res = client.post("/api/posts", data="hello", content_type="text/plain")
    assert res.status_code == 400
    assert res.get_json()["error"]["code"] == "INVALID_JSON"


def test_get_missing_post_returns_404(client):
    res = client.get("/api/posts/9999")
    assert res.status_code == 404
    assert res.get_json()["error"]["code"] == "POST_NOT_FOUND"


def test_add_comment(client):
    post_id = make_post(client).get_json()["id"]
    res = client.post(f"/api/posts/{post_id}/comments", json={"author": "student02", "body": "TLB 때문이에요"})
    assert res.status_code == 201

    detail = client.get(f"/api/posts/{post_id}").get_json()
    assert [c["body"] for c in detail["comments"]] == ["TLB 때문이에요"]
    assert client.get("/api/posts").get_json()["posts"][0]["comment_count"] == 1


def test_comment_on_missing_post_returns_404(client):
    res = client.post("/api/posts/9999/comments", json={"author": "a", "body": "b"})
    assert res.status_code == 404


def test_agent_run_validates_request(client):
    # Agent 동작 자체는 Day 5 tests/test_agent.py에서 다룬다. 여기서는 입력 검증만.
    assert client.post("/api/agent/run", json={"request": "  "}).status_code == 400
    assert client.post("/api/agent/run", json={}).status_code == 400
