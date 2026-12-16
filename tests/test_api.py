"""게시판 기본 기능 테스트. 실행: python -m pytest -q

매 테스트마다 임시 폴더에 새 DB를 만들어 seed를 넣으므로 forum.db는 건드리지 않는다.
"""
import pytest

import db
import seed
from app import create_app
from seed_data import SEED_POSTS


@pytest.fixture
def client(tmp_path):
    app = create_app(database=str(tmp_path / "test.db"))
    return app.test_client()


def test_seed_has_30_or_more_posts(client):
    data = client.get("/api/posts").get_json()
    assert data["total"] == len(SEED_POSTS) >= 30
    first = data["posts"][0]
    assert {"id", "title", "author", "tags", "created_at", "comment_count"} <= first.keys()


def test_seed_add_keeps_existing_posts(tmp_path):
    path = str(tmp_path / "add.db")
    conn = db.connect(path)
    db.init_db(conn)
    seed.insert_posts(conn, SEED_POSTS[:32])
    mine = db.create_post("내가 쓴 글", "본문", "나", [], conn=conn)
    assert seed.add_missing(path) == len(SEED_POSTS) - 32
    assert seed.add_missing(path) == 0  # 두 번 돌려도 중복으로 안 들어간다
    assert conn.execute("SELECT title FROM posts WHERE id = ?", (mine,)).fetchone()["title"] == "내가 쓴 글"
    assert conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == len(SEED_POSTS) + 1
    conn.close()


def test_list_is_newest_first_and_paged(client):
    page1 = client.get("/api/posts").get_json()["posts"]
    page2 = client.get("/api/posts?page=2").get_json()["posts"]
    dates = [p["created_at"] for p in page1 + page2 if "공지" not in p["tags"]]  # 공지는 고정이라 제외
    assert dates == sorted(dates, reverse=True)
    assert len(page1) == 10 and page1[0]["id"] != page2[0]["id"]


def test_filter_by_tag_search_and_open(client):
    tagged = client.get("/api/posts?tag=malloc").get_json()["posts"]
    assert tagged and all("malloc" in p["tags"] for p in tagged)

    found = client.get("/api/posts?q=alarm-priority").get_json()
    assert found["total"] >= 3  # 중복 탐지 시연용 묶음 A

    open_posts = client.get("/api/posts?status=open").get_json()["posts"]
    assert open_posts and all(p["comment_count"] == 0 for p in open_posts)


def test_get_post_detail_and_404(client):
    post = client.get("/api/posts/1").get_json()
    assert post["title"] and post["body"] and isinstance(post["comments"], list)
    res = client.get("/api/posts/9999")
    assert res.status_code == 404 and "error" in res.get_json()


def test_create_post_cleans_tags(client):
    res = client.post("/api/posts", json={
        "title": "  새 질문  ", "body": "본문", "author": "테스터", "tags": "PintOS, #thread, pintos, ",
    })
    assert res.status_code == 201
    post = res.get_json()
    assert post["title"] == "새 질문"
    assert post["tags"] == ["pintos", "thread"]  # 소문자화·# 제거·중복 제거
    # 공지는 맨 위 고정이라, 공지를 뺀 첫 글이 방금 쓴 글이어야 한다
    posts = [p for p in client.get("/api/posts").get_json()["posts"] if "공지" not in p["tags"]]
    assert posts[0]["id"] == post["id"]


@pytest.mark.parametrize("payload", [
    {"title": "", "body": "b", "author": "a"},
    {"title": "t", "body": "   ", "author": "a"},
    {"title": "t", "body": "b"},
    {"title": "t" * 101, "body": "b", "author": "a"},
    {"title": "t", "body": "b", "author": "a", "tags": "a,b,c,d"},
    {"title": "t", "body": "b", "author": "a", "tags": 3},
])
def test_create_post_rejects_bad_input(client, payload):
    res = client.post("/api/posts", json=payload)
    assert res.status_code == 400 and res.get_json()["error"]


def test_create_post_requires_json(client):
    res = client.post("/api/posts", data="title=x")
    assert res.status_code == 400


def test_add_comment(client):
    open_id = client.get("/api/posts?status=open").get_json()["posts"][0]["id"]
    res = client.post(f"/api/posts/{open_id}/comments", json={"author": "코치", "body": "답변"})
    assert res.status_code == 201
    post = client.get(f"/api/posts/{open_id}").get_json()
    assert post["comment_count"] == 1 and post["comments"][0]["body"] == "답변"

    assert client.post("/api/posts/9999/comments", json={"author": "a", "body": "b"}).status_code == 404
    assert client.post(f"/api/posts/{open_id}/comments", json={"author": "a"}).status_code == 400


def test_pages_render_and_escape_html(client):
    assert client.get("/").status_code == 200
    assert client.get("/?tag=pintos&q=alarm&status=open").status_code == 200
    assert client.get("/write").status_code == 200
    assert client.get("/posts/9999").status_code == 404

    pid = client.post("/api/posts", json={
        "title": "<script>alert(1)</script>", "body": "x", "author": "a",
    }).get_json()["id"]
    html = client.get(f"/posts/{pid}").get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html  # Jinja 자동 이스케이프
    assert "&lt;script&gt;" in html


# ---------- Day 4: 비슷한 글 ----------

def test_similar_posts_returns_duplicates(tmp_path, fake_llm):
    client = create_app(database=str(tmp_path / "sim.db")).test_client()
    res = client.post("/api/posts/similar", json={"title": "alarm priority 테스트 실패", "body": "alarm 순서"})
    assert res.status_code == 200
    data = res.get_json()
    ids = [r["id"] for r in data["results"]]
    assert {3, 17, 29} <= set(ids)
    assert len(ids) == len(set(ids))  # 글 단위로 한 번씩
    assert all(r["score"] >= data["min_score"] for r in data["results"])
    assert {"title", "tags", "comment_count"} <= data["results"][0].keys()
    # 재작성(generate) 없이 임베딩만 쓴다
    assert fake_llm.generate_calls == [] and fake_llm.rewrite_calls == []


def test_similar_posts_needs_title(client):
    assert client.post("/api/posts/similar", json={"title": "  ", "body": "x"}).status_code == 400
    assert client.post("/api/posts/similar", json={"title": "제목", "body": 3}).status_code == 400


def test_similar_posts_llm_error(tmp_path, monkeypatch):
    import rag
    from llm import LLMError

    def boom(*a, **kw):
        raise LLMError("rate_limit", "요청이 너무 많아.")
    monkeypatch.setattr(rag.llm, "embed", boom)
    client = create_app(database=str(tmp_path / "e.db")).test_client()
    res = client.post("/api/posts/similar", json={"title": "fork printf"})
    assert res.status_code == 429 and res.get_json()["error"] == "요청이 너무 많아."


def test_write_page_has_similar_box(client):
    html = client.get("/write").get_data(as_text=True)
    assert 'id="w-similar"' in html


# ---------- 공지 ----------

def test_notice_pinned_on_top_of_list(client):
    # 새 글을 올려도 공지(#32)가 1페이지 맨 위에 남는다
    client.post("/api/posts", json={"title": "새 질문", "body": "본문", "author": "tester", "tags": "c"})
    posts = client.get("/api/posts").get_json()["posts"]
    assert "공지" in posts[0]["tags"]
    assert posts[1]["title"] == "새 질문"  # 공지 다음은 최신순
    page2 = client.get("/api/posts?page=2").get_json()["posts"]
    assert all("공지" not in p["tags"] for p in page2)


def test_similar_excludes_notice(tmp_path, fake_llm):
    client = create_app(database=str(tmp_path / "n.db")).test_client()
    # 가짜 임베딩에서 공지와 겹치는 키워드(proxy, malloc)를 넣어도 공지는 안 나온다
    res = client.post("/api/posts/similar", json={"title": "proxy malloc 질문"}).get_json()
    assert res["results"] and all("공지" not in r["tags"] for r in res["results"])


# ---------- AI 요약 (상세 화면 버튼) ----------

def test_post_summary_uses_cache(tmp_path, fake_llm):
    client = create_app(database=str(tmp_path / "sum.db")).test_client()
    fake_llm.answer = "질문: q\n답변: a\n남은 문제: 없음"
    first = client.post("/api/posts/9/summary").get_json()
    assert first["summary"] == fake_llm.answer and first["cached"] is False and first["comment_count"] == 1
    second = client.post("/api/posts/9/summary").get_json()
    assert second["cached"] is True and len(fake_llm.generate_calls) == 1  # 글이 그대로면 다시 안 부른다

    client.post("/api/posts/9/comments", json={"author": "a", "body": "추가 답변"})
    third = client.post("/api/posts/9/summary").get_json()
    assert third["cached"] is False and third["comment_count"] == 2  # 댓글이 달리면 새로 요약


def test_post_summary_errors(tmp_path, monkeypatch):
    from llm import LLMError
    import summary
    client = create_app(database=str(tmp_path / "sum.db")).test_client()
    assert client.post("/api/posts/9999/summary").status_code == 404

    def boom(*a, **kw):
        raise LLMError("rate_limit", "한도 초과")
    monkeypatch.setattr(summary.llm, "generate", boom)
    res = client.post("/api/posts/9/summary")
    assert res.status_code == 429 and res.get_json()["error"] == "한도 초과"


# ---------- 게시판 라디오 ----------

def test_radio_channels(tmp_path, fake_llm):
    import db
    import radio
    app = create_app(database=str(tmp_path / "radio.db"))
    client = app.test_client()
    with app.app_context():
        chans = radio.channels(db.get_db())
        assert [c["freq"] for c in chans] == ["88.1", "91.5", "95.7"]
        waiting, recent, brief = (c["items"] for c in chans)
        assert waiting and all(db.get_post(it["id"])["comment_count"] == 0 for it in waiting)
        assert all("공지" not in db.get_post(it["id"])["tags"] for it in waiting)
        assert recent and brief == []  # 요약을 아무도 안 만들었으면 브리핑은 비어 있다(LLM 안 부름)
        assert fake_llm.generate_calls == []

    # 요약을 만들면 브리핑에 "답변:" 줄이 나온다
    fake_llm.answer = "질문: q\n답변: 버퍼를 비워\n남은 문제: 없음"
    client.post("/api/posts/9/summary")
    with app.app_context():
        brief = radio.channels(db.get_db())[2]["items"]
        assert brief[0]["id"] == 9 and brief[0]["text"] == "버퍼를 비워"

    # 댓글이 달리면 요약이 낡았으니 빠지고, 새 답변 채널 맨 앞에 온다
    client.post("/api/posts/9/comments", json={"author": "a", "body": "새 댓글"})
    with app.app_context():
        chans = radio.channels(db.get_db())
        assert chans[2]["items"] == []
        assert chans[1]["items"][0]["id"] == 9 and chans[1]["items"][0]["text"] == "a: 새 댓글"

    html = client.get("/").get_data(as_text=True)
    assert 'id="radio-data"' in html and "radio.js" in html
