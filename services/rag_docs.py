"""게시글을 RAG용 문서 텍스트로 바꾸고 chunk로 나누는 모듈.   ★ 직접 구현할 파일 ★

흐름:  게시글(dict) → post_to_document → 문서 텍스트 → chunk_text → chunk 목록
       build_chunks는 DB의 게시글마다 이 두 단계를 거친 뒤, 각 chunk에 메타데이터를 붙인다.

테스트:  pytest tests/test_rag_docs.py -v
"""
import sqlite3

import config
from db import posts_repo as repo


def post_to_document(post: dict) -> str:
    """게시글 하나를 검색용 텍스트 하나로 합친다.

    입력 post는 posts_repo.get_post()가 돌려주는 dict다.
        {"id", "title", "body", "author", "created_at",
         "tags": ["운영체제", ...],
         "comments": [{"author", "body", "created_at", ...}, ...]}

    규칙 (러닝로그 Day 2 "게시글의 어떤 필드를 합칠지" 참고)
        - 제목, 태그, 본문, 댓글 본문은 텍스트에 넣는다.
        - 작성자와 작성일은 넣지 않는다. 의미 검색에 잡음이 되므로 메타데이터로 따로 관리한다.
        - 태그가 없으면 태그 줄을, 댓글이 없으면 댓글 부분 전체를 생략한다.

    형식은 자유롭게 정하면 된다. 예시:
        제목: RAG에서 chunk size는 어떻게 정하나요?
        태그: RAG, 임베딩
        본문: ...
        댓글:
        - 첫 번째 댓글 본문
        - 두 번째 댓글 본문

    힌트
        - lines 리스트에 한 줄씩 append하고, 마지막에 "\\n".join(lines)로 합친다.
        - 태그 목록은 ", ".join(post["tags"])로 한 줄로 만든다.
    """
    # TODO: 구현
    lines = []

    if post.get("title"):
        lines.append(f"제목: {post['title']}")

    tags = post.get("tags")
    if tags:
        lines.append(f"태그: {', '.join(tags)}")

    if post.get("body"):
        lines.append(f"본문: {post['body']}")

    comments = post.get("comments")
    if comments:
        lines.append("댓글:")
        for comment in comments:
            if comment.get("body"):
                lines.append(f"- {comment['body']}")

    return "\n".join(lines)


def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """text를 size 글자씩 자르되, 이웃한 chunk끼리 overlap 글자만큼 겹치게 한다.

    테스트가 확인하는 규칙
        - size가 0 이하이거나, overlap이 음수이거나, overlap이 size 이상이면 ValueError를 낸다.
        - text가 비어 있거나 공백뿐이면 빈 리스트를 돌려준다.
        - text가 size 이하면 자르지 않고 [text]를 돌려준다.
        - 모든 chunk는 size 글자 이하다.
        - 앞 chunk의 마지막 overlap 글자와 다음 chunk의 처음 overlap 글자가 같다.
        - 마지막 chunk는 text의 끝까지 포함한다. (빠지는 내용이 없어야 한다)

    예시: 1000자 text, size=500, overlap=100
        start = 0   → text[0:500]
        start = 400 → text[400:900]     (매번 size - overlap = 400글자씩 이동)
        start = 800 → text[800:1000]    (text 끝에 닿았으므로 여기서 멈춤)

    힌트
        - step = size - overlap
        - while 문에서 start를 step씩 늘리며 text[start:start + size]를 append한다.
        - start + size >= len(text)이면 끝까지 담은 것이므로 break한다.
          이 조건이 없으면 앞 chunk에 이미 들어간 내용만으로 된 조각이 하나 더 생긴다.

    더 해 보기 (선택, 테스트를 통과한 뒤)
        자르는 위치를 문장 끝(". ", "\\n")에 맞추면 문장이 중간에 잘리지 않는다.
        이렇게 바꾸면 "overlap 글자가 같다" 테스트가 더 이상 맞지 않으므로 테스트도 함께 고친다.
    """
    # TODO: 구현
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid size or overlap parameters")

    if not text or not text.strip():
        return []

    if len(text) <= size:
        return [text]

    step = size - overlap
    start = 0
    chunks = []

    while True:
        chunks.append(text[start : start + size])

        if start + size >= len(text):
            break
        
        start += step
    
    return chunks


def build_chunks(
    conn: sqlite3.Connection,
    size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
    post_ids: list[int] | None = None,
) -> list[dict]:
    """DB의 게시글들을 chunk 목록으로 만든다.

    post_ids가 None이면 전체 게시글을, 값이 있으면 그 게시글들만 처리한다.
    (댓글이 달린 글 하나만 다시 색인할 때 post_ids를 쓴다)

    반환값은 아래 dict의 리스트다. 게시글 id 오름차순으로, 같은 글 안에서는 chunk_idx 순서로 정렬한다.
        {
            "chunk_id": "19-0",      # f"{post_id}-{chunk_idx}" 형식, 전체에서 겹치지 않음
            "post_id": 19,
            "chunk_idx": 0,          # 한 게시글 안에서 0부터 매기는 번호
            "title": "malloc lab 회고: ...",   # Day 3에서 출처를 보여 줄 때 쓰는 메타데이터
            "text": "제목: ...\\n...",          # 실제로 임베딩할 텍스트
        }

    힌트
        - 전체 게시글 id는 conn.execute("SELECT id FROM posts ORDER BY id").fetchall()로 가져오고,
          각 행에서 row["id"]로 꺼낸다.
          repo.list_posts는 쓰지 않는다. 최신순으로 정렬되고, 댓글 본문 없이 댓글 수만 돌려주기 때문이다.
        - 태그와 댓글까지 포함한 게시글은 repo.get_post(conn, post_id)로 가져온다.
        - 게시글마다 post_to_document → chunk_text를 거친 뒤, enumerate로 chunk_idx를 붙인다.
    """
    # TODO: 구현

    if post_ids is None:
        rows = conn.execute("SELECT id FROM posts ORDER BY id").fetchall()
        target_ids = [row["id"] for row in rows]
    else:
        target_ids = sorted(post_ids)

    chunk_posts = []

    for tid in target_ids:
        post = repo.get_post(conn, tid)
        if not post:
            continue

        doc_text = post_to_document(post)
        chunks = chunk_text(doc_text, size=size, overlap=overlap)
        
        for chunk_idx, text in enumerate(chunks):
            chunk_posts.append({
                "chunk_id": f"{tid}-{chunk_idx}",
                "post_id": tid,
                "chunk_idx": chunk_idx,
                "title": post["title"],
                "text": text,
            })

    return chunk_posts