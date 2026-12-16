# 게시판 MCP 서버 (Streamable HTTP, http://127.0.0.1:8001/mcp)
#
# 실행: 프로젝트 루트에서 python -m app.mcp_server
#   (app/config.py가 .env를 현재 폴더 기준으로 찾아서, 루트에서 실행해야 해요)
#
# FastAPI 앱(:8000)과 따로 실행되고, 같은 DB와 RAG 부품(app/rag)을 써요.
# SDK는 mcp 2.x: FastMCP가 아니라 MCPServer, host/port는 run()에 넘겨요.

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from app.db import SessionLocal
from app.rag.chunk import RagChunk
from app.rag.embedding.embedding import embed_query, embed_text
from app.rag.search import TOP_K, search
from app.rag.store import load_index

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.models.models import Comments, Posts
from collections import Counter
from datetime import datetime, timedelta

mcp = MCPServer(
    name="jungle-board-mcp",
    version="0.1.0",
    instructions="정글 게시판 MCP",
)

# 글 단위로 묶기 전에 가져올 청크 수. 글 하나당 청크가 평균 5개쯤이라 글 5개를 얻으려면 25개 이상 필요해요.
CANDIDATE_CHUNKS = 30

# 중복되는 글을 가지고 올때 기준이 되는 점수
DUPLICATE_SCORE = 0.8

# 비슷한 글의 태그를 가지고 올 때 기준이 되는 점수
TAG_SCORE=0.6


def best_chunk_per_post(
    results: list[tuple[float, RagChunk]],
) -> list[tuple[float, RagChunk]]:
    """search() 결과(점수 높은 순)에서 post_id마다 가장 점수 높은 청크 하나만 남긴다. 순서는 유지."""
    best: dict[int, tuple[float, RagChunk]] = {}
    for score, chunk in results:
        if chunk.post_id not in best:  # 점수 순이라 처음 만난 청크가 그 글의 1등
            best[chunk.post_id] = (score, chunk)
    return list(best.values())


@mcp.tool()
def search_posts(query: str) -> str:
    """정글 게시판에서 질문과 관련된 게시글을 의미 기반으로 검색한다.

    공지, 일정, 발표, 학습 질문(알고리즘, 운영체제, 네트워크 등), 프로젝트 회고처럼
    게시판에 올라온 내용을 물을 때 사용한다.
    결과로 관련 글의 id, 제목, 관련 부분, 유사도 점수를 돌려준다.
    query는 키워드 하나보다 "동적 계획법(DP) 문제 푸는 방법"처럼 문장으로 쓰면 더 잘 찾는다.
    """
    # 세션은 load_index까지만. Gemini 호출(몇 초) 동안 DB 연결을 붙잡지 않으려고요.
    with SessionLocal() as db:
        index = load_index(db)
    if not index:
        raise ToolError("검색 인덱스가 비어 있어요. 서버 관리자가 scripts/build_rag_index.py를 먼저 실행해야 해요.")

    query_vector = embed_query(query)
    results = search(query_vector, index, top_k=CANDIDATE_CHUNKS)
    posts = best_chunk_per_post(results)[:TOP_K]

    # ToolError 메시지는 LLM에게 전달돼요. 다른 검색어로 다시 시도하게 하려고 다음 행동을 적어요.
    if not posts:
        raise ToolError(
            f"'{query}'와 관련된 게시글을 찾지 못했어요. "
            "다른 표현이나 더 구체적인 문장으로 다시 검색해 보세요."
        )

    lines = [f"'{query}' 검색 결과 게시글 {len(posts)}개 (점수는 1.0에 가까울수록 관련이 높음):"]
    for score, chunk in posts:
        lines.append(f"[#{chunk.post_id}] {chunk.title} (점수 {score:.3f})")
        snippet = " ".join(chunk.chunk.split())  # 줄바꿈을 공백으로: 결과 한 건이 여러 줄로 흩어지지 않게
        lines.append(f"  관련 부분: {snippet}")
    return "\n".join(lines)


@mcp.tool()
def detect_duplicate(title:str, body: str) -> str:
    """새 게시글을 올리기 전에, 이미 비슷한 내용의 글이 게시판에 있는지 확인한다.

    사용자가 글을 쓰거나 올리려고 할 때 먼저 호출한다.
    title에는 새 글의 제목, body에는 본문을 넣는다.
    유사도 0.8 이상인 기존 글을 중복 후보로 돌려준다(글 id, 제목, 관련 부분, 점수).
    점수가 1.0에 가까울수록 같은 내용일 가능성이 높다.
    후보가 없으면 중복이 없다는 문장을 돌려준다.
    """
    # 세션은 load_index까지만. Gemini 호출(몇 초) 동안 DB 연결을 붙잡지 않으려고요.
    with SessionLocal() as db:
        index = load_index(db)
    if not index:
        raise ToolError("검색 인덱스가 비어 있어요. 서버 관리자가 scripts/build_rag_index.py를 먼저 실행해야 해요.")

    post=f"제목:{title}\n본문:{body[:300]}"
    post_vector=embed_text(post)
    results=search(post_vector,index,top_k=CANDIDATE_CHUNKS,min_score=DUPLICATE_SCORE)
    posts=best_chunk_per_post(results)[:TOP_K]

    lines = [f"비슷한 내용의 게시물들: {len(posts)}개 (점수는 1.0에 가까울수록 관련이 높음):"]
    for score, chunk in posts:
        lines.append(f"[#{chunk.post_id}] {chunk.title} (점수 {score:.3f})")
        snippet = " ".join(chunk.chunk.split())  # 줄바꿈을 공백으로: 결과 한 건이 여러 줄로 흩어지지 않게
        lines.append(f"  관련 부분: {snippet}")
    return "\n".join(lines)


@mcp.tool()
def suggest_tags(title:str, body: str) -> str:
    """새 게시글에 붙일 태그를 정할 때, 게시판에 이미 있는 태그 중에서 후보를 추천한다.

    사용자가 글을 쓰면서 태그를 정하거나 추천을 원할 때 호출한다.
    title에는 새 글의 제목, body에는 본문을 넣는다.
    내용이 비슷한 기존 글들을 찾아, 그 글들에 쓰인 태그를 많이 쓰인 순서로 돌려준다.
    비슷한 글이 없으면 게시판 전체에서 많이 쓰인 태그를 돌려준다.
    돌려준 태그 중에서 고르고, 새 태그는 기존 태그로 표현할 수 없을 때만 제안한다.
    """
    # 세션은 load_index까지만. Gemini 호출(몇 초) 동안 DB 연결을 붙잡지 않으려고요.
    with SessionLocal() as db:
        index = load_index(db)
    if not index:
        raise ToolError("검색 인덱스가 비어 있어요. 서버 관리자가 scripts/build_rag_index.py를 먼저 실행해야 해요.")
    
    post=f"제목:{title}\n본문:{body[:300]}"
    post_vector=embed_text(post)
    results=search(post_vector,index,top_k=CANDIDATE_CHUNKS,min_score=TAG_SCORE)
    posts=best_chunk_per_post(results)[:TOP_K]

    post_ids=[chunk.post_id for _, chunk in posts]
    with SessionLocal() as db:
        stmt = (
        select(Posts)
        .options(selectinload(Posts.tags))
        .where(Posts.id.in_(post_ids))
        )
        tags_by_post={
            post.id:[tag.name for tag in post.tags]
            for post in db.scalars(stmt)
        }

    tag_counts=Counter(
        name for names in tags_by_post.values() for name in names
    )
    tag_counts.most_common()

    lines = [f"비슷한 기존 글 {len(posts)}개에서 쓰인 태그 (많이 쓰인 순):"]
    for name, count in tag_counts.most_common():
        lines.append(f"- {name} ({count}개 글)")

    lines.append("")
    lines.append("근거가 된 글:")
    for score, chunk in posts:
        tags = ", ".join(tags_by_post.get(chunk.post_id, []))
        lines.append(f"[#{chunk.post_id}] {chunk.title} (점수 {score:.3f}) 태그: {tags}")

    lines.append("")
    lines.append("새 태그를 만들기보다 위 태그나 게시판의 기존 태그 중에서 고르세요.")
    return "\n".join(lines)


# ──────────────────────────────────────────────
# Agent용 댓글 도구 두 개
# ──────────────────────────────────────────────
# 요약이나 논쟁 판단은 하지 않아요. DB에서 읽어 글로 돌려주기만 하고, 판단은 이 결과를 받은 LLM이 해요.
#
#   get_post_comments(33)  글 번호를 알 때. comment_summary, moderation이 써요
#   get_active_posts()     글 번호를 모를 때. 최근 댓글이 많은 글 몇 개를 댓글까지 한 번에 돌려줘요.
#                          moderation이 글마다 get_post_comments를 따로 부르면 루프 바퀴와
#                          도구 호출 제한(MAX_CALLS_PER_TOOL)에 걸려서, 한 번에 읽게 만들었어요.
#
# 돌려주는 글 하나의 모양 (format_post_with_comments):
#   [#33] RAG 검색 결과가 엉뚱하게 나올 때 확인한 순서 (작성자 student07)
#   태그: RAG, 회고
#   본문: 어제 하루 종일 RAG 검색이 ...
#
#   댓글 3개 (오래된 순):
#   1. student02 (12-09 23:05): 공통 문구 때문에 ...

# 본문과 댓글 하나를 LLM에게 넘길 때 자르는 길이. 길게 넘기면 Gemini 사용량이 커져요.
POST_BODY_LIMIT = 500
COMMENT_LIMIT = 300
# get_active_posts에서 글 하나당 보여 줄 댓글 수 (최근 것부터). 글 여러 개를 한 번에 넘기니 더 줄여요
ACTIVE_COMMENTS_PER_POST = 20


def format_post_with_comments(post: Posts, max_comments: int | None = None) -> list[str]:
    """글 하나와 댓글을 줄 목록으로. post.comments와 post.tags가 미리 읽혀 있어야 해요 (selectinload)."""
    body = " ".join(post.body[:POST_BODY_LIMIT].split())  # 줄바꿈을 공백으로
    lines = [
        f"[#{post.id}] {post.title} (작성자 {post.author})",
        f"태그: {', '.join(tag.name for tag in post.tags) or '없음'}",
        f"본문: {body}",
        "",
    ]
    # 댓글이 없으면 post.comments는 None이 아니라 []. 에러가 아니라 정상 결과로 돌려줘요
    if not post.comments:
        lines.append("댓글이 없어요.")
        return lines

    comments = sorted(post.comments, key=lambda c: c.created_at)  # 관계에 순서가 없어서 직접 정렬
    if max_comments is not None and len(comments) > max_comments:
        lines.append(f"댓글 {len(comments)}개 중 최근 {max_comments}개 (오래된 순):")
        comments = comments[-max_comments:]
    else:
        lines.append(f"댓글 {len(comments)}개 (오래된 순):")

    for number, comment in enumerate(comments, start=1):
        text = " ".join(comment.body[:COMMENT_LIMIT].split())
        written = comment.created_at.strftime("%m-%d %H:%M")
        lines.append(f"{number}. {comment.author} ({written}): {text}")
    return lines


@mcp.tool()
def get_post_comments(post_id: int) -> str:
    """게시글 하나의 제목, 본문, 댓글 목록을 작성 시각 순서로 돌려준다.

    특정 게시글의 댓글 흐름을 정리하거나, 댓글에서 논쟁이나 비난이 있는지 점검할 때 호출한다.
    post_id는 게시글 번호다. 번호를 모르면 먼저 search_posts로 글을 찾아 [#번호]를 확인한다.
    """
    with SessionLocal() as db:
        stmt = (
            select(Posts)
            .options(selectinload(Posts.comments), selectinload(Posts.tags))
            .where(Posts.id == post_id)
        )
        post = db.scalar(stmt)  # Posts 하나 또는 None

        if post is None:
            raise ToolError(f"{post_id}번 게시글이 없어요. search_posts로 글을 먼저 찾아 번호를 확인하세요.")

        return "\n".join(format_post_with_comments(post))


@mcp.tool()
def get_active_posts(days: int = 7, limit: int = 3) -> str:
    """최근 며칠 동안 댓글이 가장 많이 달린 게시글 몇 개를, 각 글의 댓글과 함께 한 번에 돌려준다.

    운영자가 게시판 전체에서 논쟁이나 비난이 있는 댓글을 점검할 때, 글 번호를 모르면 먼저 호출한다.
    days는 최근 며칠(1~90, 기본 7), limit은 가져올 글 수(1~5, 기본 3)다.
    """
    # LLM이 days=1000, limit=50처럼 크게 넣어도 결과가 너무 길어지지 않게 범위를 묶어요
    days = min(max(days, 1), 90)
    limit = min(max(limit, 1), 5)
    since = datetime.now() - timedelta(days=days)

    with SessionLocal() as db:
        # ① 최근 days일 안에 달린 댓글 수로 글 순위 매기기
        #   SELECT post_id, count(*) FROM comments WHERE created_at >= since
        #   GROUP BY post_id ORDER BY count DESC, post_id LIMIT limit
        comment_count = func.count(Comments.id).label("comment_count")
        ranking = db.execute(
            select(Comments.post_id, comment_count)
            .where(Comments.created_at >= since)
            .group_by(Comments.post_id)
            .order_by(comment_count.desc(), Comments.post_id)
            .limit(limit)
        ).all()

        if not ranking:
            return f"최근 {days}일 동안 댓글이 달린 게시글이 없어요. days를 늘려서 다시 확인해 보세요."

        # ② 그 글들을 댓글과 함께 읽기. in_()은 순서를 지켜 주지 않아서 dict로 받은 뒤 ① 순서대로 꺼내요
        post_ids = [post_id for post_id, _count in ranking]
        posts = {
            post.id: post
            for post in db.scalars(
                select(Posts).options(selectinload(Posts.comments), selectinload(Posts.tags)).where(Posts.id.in_(post_ids))
            )
        }

        lines = [f"최근 {days}일 동안 댓글이 많이 달린 게시글 {len(ranking)}개:"]
        for post_id, count in ranking:
            lines.append("")
            lines.append(f"── 최근 {days}일 댓글 {count}개 ──")
            lines.extend(format_post_with_comments(posts[post_id], max_comments=ACTIVE_COMMENTS_PER_POST))
        return "\n".join(lines)


# [확인] 프로젝트 루트에서:
#   python -c "from app.mcp_server import get_post_comments as g; print(g(33))"     → 글과 댓글 3개
#   python -c "from app.mcp_server import get_post_comments as g; print(g(9999))"   → ToolError
#   python -c "from app.mcp_server import get_active_posts as g; print(g())"         → 최근 7일 댓글 많은 글 3개


# 맨 아래에 둬야 해요. run()은 서버가 끝날 때까지 안 돌아와서, 위의 도구 정의가 먼저 끝나 있어야 해요.
if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8001, stateless_http=True)
