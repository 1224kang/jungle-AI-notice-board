from fastapi import APIRouter, Depends, HTTPException

from app.schemas.comments import CommentRes, CommentsCreate
from app.services.posts_service import PostsService, get_posts_service

comments = APIRouter(prefix="/api/comments")


# (BackgroundTasks 4단계) 댓글이 달리면, 응답을 보낸 뒤 "그 글"을 다시 맞추기
#
# [먼저 알아 둘 것] 댓글인데 왜 글을 다시 임베딩하나?
#   post_to_document(document.py)가 댓글까지 문서에 넣어요. 댓글이 달리면 그 글의 마지막 청크 내용이 바뀌거나,
#   청크가 하나 늘어나요. sync_post_embeddings가 지문(text_hash)을 비교해서 바뀐 청크만 다시 임베딩해요.
#
# [BG 힌트 4-1] 방법은 posts.py의 3단계와 같아요. (BackgroundTasks import, 인자 추가, add_task)
#
# [BG 힌트 4-2] index_post에 넘길 값은 댓글 id가 아니라 "게시글 id"예요.
#   이 함수에서 게시글 id는 어느 변수에 들어 있나요? (함수 인자를 보세요)
#
# [BG 힌트 4-3] 글이 없어서 404를 낼 때는 예약하지 않아야 해요.
#   add_task를 어디에 두면 raise 할 때 자연스럽게 건너뛰게 될까요?
#
# [알아 둘 것] posts.py 맨 아래 add_api_route("/comments", write_comments, ...)가 이 함수를 그대로 다시 등록해요.
#   그래서 여기 하나만 고치면 /api/comments/ 와 /api/posts/comments 둘 다 적용돼요.
@comments.post("/", tags=["comments"], response_model=CommentRes)
def write_comments(
    id: int, req: CommentsCreate, service: PostsService = Depends(get_posts_service)
):
    comment = service.write_comments(id, req)
    if comment is None:
        raise HTTPException(status_code=404, detail="게시글을 찾을 수 없습니다.")
    return comment
