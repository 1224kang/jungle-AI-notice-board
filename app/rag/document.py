from dataclasses import dataclass

# [힌트 0] import 경로
#   다른 파일들(routers/posts.py 등)은 어떻게 import하는지 보세요.
#   서버는 프로젝트 루트에서 `app.main`으로 실행되니까, 경로가 `app.`으로 시작해야 해요.
from app.models.models import Posts
from app.schemas.rag import RagDocument


# [힌트 1] "문서 하나"의 모양을 먼저 정하세요 (이 함수보다 위에).
#   문서에 꼭 있어야 하는 것:
#     - 임베딩하고 LLM에게 보여 줄 텍스트
#     - 나중에 RagSource(id, title)를 만들 때 쓸 게시글 id, 제목
#   이 세 개를 묶을 자료형을 고르세요.
#     후보: dataclass / Pydantic BaseModel / dict
#     생각해 볼 것: 만든 뒤에 값이 바뀔 일이 있나? 오타 난 키를 바로 잡아 주는 게 좋은가?
#   이름도 정하세요 (예: RagDocument). 아래 함수의 반환 타입이 이게 돼요.



# 텍스트(게시글) -> 문서
# [힌트 2] 함수 이름과 반환 타입
#   - 지금 반환 타입 자리에 `document.py`(파일 이름)가 들어가 있어요. 힌트 1에서 만든 클래스가 와야 해요.
#   - 받는 건 "텍스트"가 아니라 게시글(Posts) 하나예요. 이름이 하는 일을 그대로 말하게 지어 보세요.
def post_to_document(post: Posts) -> RagDocument:
    # [힌트 3] 텍스트에 넣을 재료를 하나씩 꺼내세요. (models.py의 Posts 참고)
    #   - post.title, post.body
    #   - post.tags     → Tags 객체의 리스트예요. 문자열이 아니라서 .name을 꺼내야 해요.
    #   - post.comments → Comments 객체의 리스트예요. 댓글 내용은 .body예요.
    #   author, created_at도 넣을지 생각해 보세요. "작성자가 누구야?" 같은 질문을 받을 건가요?
    tag_names = [tag.name for tag in post.tags]
    comment_bodies = [comment.body for comment in sorted(post.comments, key=lambda c: c.id)]

    # [힌트 4] 비어 있는 경우를 처리하세요.
    #   태그가 없거나 댓글이 없는 게시글이면 "태그: " 처럼 빈 라벨만 남지 않게 하세요.
    #   (빈 줄을 아예 빼는 것과 "태그: 없음"이라고 쓰는 것, 어느 쪽이 검색에 나을지도 생각해 보세요.)
    # → 여기서는 빈 줄을 아예 뺐어요. "없음"이라는 단어가 검색 점수에 섞이지 않게 하려고요.
    lines = [f"제목: {post.title}", f"작성자: {post.author}"]
    if tag_names:
        lines.append(f"태그: {', '.join(tag_names)}")
    lines.append(f"본문: {post.body}")
    if comment_bodies:
        lines.append("댓글:")
        lines.extend(f"- {body}" for body in comment_bodies)

    # [힌트 5] 라벨을 붙여 한 덩어리 텍스트로 합치세요.
    #   예시 모양:
    #     제목: ...
    #     태그: ..., ...
    #     본문: ...
    #     댓글:
    #     - ...
    #   리스트를 문자열로 합칠 땐 ", ".join(...) / "\n".join(...)을 떠올려 보세요.
    text = "\n".join(lines)

    # [힌트 6] 힌트 1의 자료형에 텍스트 + id + 제목을 담아 반환하세요.
    return RagDocument(post_id=post.id, title=post.title, text=text)


# [힌트 7] 직접 확인하기 (다 만든 뒤)
#   DB에서 게시글 하나를 읽어 이 함수에 넣고 결과를 print해 보세요.
#   "이 텍스트만 보고 내가 질문에 답할 수 있나?"를 눈으로 판단하면 돼요.
#   주의: post.tags, post.comments는 DB 세션이 열려 있을 때 꺼내야 해요.
#         세션이 닫힌 뒤에 접근하면 DetachedInstanceError가 나요.

