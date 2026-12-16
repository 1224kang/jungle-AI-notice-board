from fastapi import APIRouter, Depends, HTTPException

from app.routers.comments import write_comments
from app.schemas.comments import CommentRes
from app.schemas.posts import PostListRes, PostRes, PostsCreate
from app.services.posts_service import PostsService, get_posts_service

posts = APIRouter(prefix="/api/posts")


# (BackgroundTasks 3단계) 글이 저장되면, 응답을 보낸 뒤 그 글을 임베딩하기
#
# [BG 힌트 3-1] import
#   from fastapi import BackgroundTasks   (맨 위 fastapi import 줄에 이어 붙여도 돼요)
#   from app.rag.tasks import index_post
#
# [BG 힌트 3-2] 인자에 background_tasks: BackgroundTasks 를 추가하세요.
#   Depends 없이 타입만 적으면 FastAPI가 요청마다 새 객체를 넣어 줘요.
#
# [BG 힌트 3-3] 지금은 return service.create(req) 한 줄이에요. 세 줄로 나눠 보세요.
#   ① 저장한 글을 변수(post)에 받기
#   ② background_tasks.add_task(...)로 index_post 예약하기 (post.id 사용)
#   ③ post 돌려주기
#   create() 안에서 commit을 했기 때문에, ② 시점에 post.id에는 이미 값이 들어 있어요.
#
# [BG 힌트 3-4] 막히기 쉬운 곳
#   add_task(index_post(post.id))  ✗  → 괄호 때문에 "지금 바로" 실행돼요. 응답이 늦어져요.
#   add_task(index_post, post.id)  ✓  → 함수와 인자를 따로 넘겨야 "응답 뒤에" 실행돼요.
#
# [확인] 글을 쓰고, 응답이 바로 오는지 + 서버 로그에 BG 힌트 2-4의 print가 찍히는지 보세요.
@posts.post("/", tags=["posts"])
def write_posts(req: PostsCreate, service: PostsService = Depends(get_posts_service)):
    return service.create(req)


@posts.get("/list", tags=["posts"], response_model=list[PostListRes])
def get_posts(service: PostsService = Depends(get_posts_service)):
    return service.get_posts()


@posts.get("/", tags=["posts"], response_model=PostRes)
def get_post(id: int, service: PostsService = Depends(get_posts_service)):
    post = service.get_post(id)
    if post is None:
        raise HTTPException(status_code=404, detail="게시글을 찾을 수 없습니다.")
    return post


posts.add_api_route(
    "/comments", write_comments, methods=["POST"], tags=["comments"], response_model=CommentRes
)
