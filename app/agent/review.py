# 통합 시나리오: 글 쓰기 화면의 "AI로 점검"
#
#   초안(제목, 본문, 태그) → run_agent(..., request_type="post_review")
#     1바퀴: detect_duplicate + search_posts   유사 글 찾기
#     2바퀴: get_post_comments                 가장 관련 있는 글의 본문·댓글 (MCP 도구)
#     3바퀴: suggest_tags                      기존 태그
#     4바퀴: JSON 답변 (중복 가능성, 관련 글, 새 글/댓글 제안, 제목, 태그, 요약)
#   → 여기서 LLM이 준 JSON을 검증해서 화면용 ReviewRes로
#
# 검증하는 이유는 RAG 7단계 출처 검증과 같아요. LLM이 준 글 번호를 그대로 믿지 않고,
# 도구 결과에 실제로 나온 번호만 남기고 제목은 DB에서 가져와요.

import json

from sqlalchemy import select

from app.agent.agent import run_agent
from app.db import SessionLocal
from app.models.models import Posts
from app.schemas.agent import ReviewPost, ReviewRecommendation, ReviewRequest, ReviewRes

MAX_TAGS = 5


def review_post(req: ReviewRequest) -> ReviewRes:
    draft = {"title": req.title.strip(), "body": req.body.strip(), "tags": [t.strip() for t in req.tags if t.strip()]}
    # 초안을 JSON으로 넣어요. 본문에 "제목:" 같은 글자가 있어도 어디까지가 제목인지 헷갈리지 않게요
    result = run_agent(json.dumps(draft, ensure_ascii=False), request_type="post_review")
    data = result.data or {}

    # 관련 글: 도구 결과에 나온 번호만, 중복 없이
    related: list[tuple[int, str]] = []
    for item in data.get("related_posts", []):
        post_id, reason = item.get("post_id"), str(item.get("reason", ""))
        if post_id in result.seen_post_ids and post_id not in [p for p, _ in related]:
            related.append((post_id, reason))

    recommendation = data.get("recommendation") or {}
    target_id = recommendation.get("target_post_id")
    if recommendation.get("action") != "comment" or target_id not in result.seen_post_ids:
        target_id = None

    ids = {post_id for post_id, _ in related} | ({target_id} if target_id else set())
    with SessionLocal() as db:
        titles = dict(db.execute(select(Posts.id, Posts.title).where(Posts.id.in_(ids))).all()) if ids else {}
    if target_id not in titles:
        target_id = None  # 댓글을 달 글이 검증되지 않으면(지어낸 번호, 지워진 글) 새 글 작성으로

    tags = list(dict.fromkeys(t.strip() for t in data.get("tags", []) if str(t).strip()))[:MAX_TAGS]
    improved_titles = [t.strip()[:100] for t in data.get("improved_titles", []) if str(t).strip()]

    return ReviewRes(
        duplicate_level=data.get("duplicate_level", "low"),
        duplicate_reason=str(data.get("duplicate_reason", "")),
        related_posts=[
            ReviewPost(id=post_id, title=titles[post_id], reason=reason)
            for post_id, reason in related
            if post_id in titles  # 그사이 지워진 글은 빼요
        ],
        recommendation=ReviewRecommendation(
            action="comment" if target_id else "new_post",
            target_post_id=target_id,
            target_title=titles.get(target_id) if target_id else None,
            reason=str(recommendation.get("reason", "")),
        ),
        improved_titles=improved_titles,
        tags=tags,
        summary=result.answer,          # summary + "사용한 도구:" 목록
        tools_used=result.tools_used,
        steps=result.steps,
    )
