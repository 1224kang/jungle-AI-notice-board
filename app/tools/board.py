"""게시판 조회 도구. 외부 프로토콜과 무관한 데이터만 반환한다."""
from collections import Counter
from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.db import SessionLocal
from app.models.models import Comments, Posts
from app.rag.embedding.embedding import embed_text
from app.rag.rewrite import search_question
from app.rag.search import MIN_SCORE, search
from app.rag.store import load_index

DUPLICATE_SCORE = 0.8
TAG_SCORE = 0.6


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _related(text: str, *, question: bool = False, threshold: float = MIN_SCORE) -> list[dict]:
    with SessionLocal() as db:
        index = load_index(db)
    if not index:
        raise ToolError("EMPTY_INDEX", "검색 인덱스가 비어 있어요. python -m scripts.build_rag_index를 실행하세요.")

    # 도구는 게시글 목록을 반환하므로 글당 최고점 한 건만 사용한다.
    if question:
        hits = search_question(text, index, min_score=threshold, max_per_post=1)
    else:
        hits = search(embed_text(text), index, min_score=threshold, max_per_post=1, body_only=True)
    return [
        {"id": chunk.post_id, "title": chunk.title, "score": round(score, 3),
         "snippet": " ".join(chunk.chunk.split())}
        for score, chunk in hits
    ]


def search_posts(query: str) -> dict:
    """질문과 관련된 게시글을 의미로 검색한다. 글 번호를 모르면 먼저 이 도구를 쓴다."""
    posts = _related(query, question=True)
    if not posts:
        raise ToolError("NO_RESULTS", "관련 게시글을 찾지 못했어요. 다른 표현으로 검색해 보세요.")
    return {"posts": posts}


def detect_duplicate(title: str, body: str) -> dict:
    """초안과 유사한 기존 글을 중복 후보로 찾는다. 후보가 없으면 빈 목록을 반환한다."""
    return {"posts": _related(f"제목:{title}\n본문:{body[:300]}", threshold=DUPLICATE_SCORE)}


def suggest_tags(title: str, body: str) -> dict:
    """초안과 비슷한 게시글에서 자주 쓰인 태그를 빈도순으로 추천한다."""
    posts = _related(f"제목:{title}\n본문:{body[:300]}", threshold=TAG_SCORE)
    with SessionLocal() as db:
        stmt = select(Posts).options(selectinload(Posts.tags)).where(Posts.id.in_([p["id"] for p in posts]))
        tags = {p.id: [tag.name for tag in p.tags] for p in db.scalars(stmt)}
    counts = Counter()
    for post in posts:
        post["tags"] = tags.get(post["id"], [])
        counts.update(post["tags"])
    return {"posts": posts, "tags": [{"name": t, "count": n} for t, n in counts.most_common()]}


def _thread(post: Posts, limit: int | None = None) -> dict:
    comments = sorted(post.comments, key=lambda c: c.created_at)
    recent = comments[-limit:] if limit else comments
    return {
        "id": post.id, "title": post.title, "author": post.author,
        "tags": [tag.name for tag in post.tags], "body": post.body[:500],
        "comment_count": len(comments),
        "comments": [
            {"author": c.author, "body": c.body[:300], "created_at": c.created_at.isoformat()}
            for c in recent
        ],
    }


def get_post_comments(post_id: int) -> dict:
    """게시글 본문과 작성 시각순 댓글을 조회한다. 댓글 요약이나 중복 여부 확인에 쓴다."""
    with SessionLocal() as db:
        post = db.get(Posts, post_id, options=[selectinload(Posts.comments), selectinload(Posts.tags)])
        if post is None:
            raise ToolError("POST_NOT_FOUND", f"{post_id}번 글이 없어요. search_posts로 번호를 확인하세요.")
        return {"posts": [_thread(post)]}


def get_active_posts(days: int, limit: int) -> dict:
    """최근 댓글이 많이 달린 글과 글별 최신 댓글 20개를 조회한다. 게시판 논쟁 점검에 쓴다."""
    since = datetime.now() - timedelta(days=days)
    count = func.count(Comments.id)
    stmt = (
        select(Posts, count)
        .join(Comments, Comments.post_id == Posts.id)
        .where(Comments.created_at >= since)
        .group_by(Posts.id)
        .order_by(count.desc(), Posts.id)
        .limit(limit)
        .options(selectinload(Posts.comments), selectinload(Posts.tags))
    )
    with SessionLocal() as db:
        posts = [{**_thread(post, 20), "recent_comment_count": n} for post, n in db.execute(stmt)]
    return {"days": days, "posts": posts}
