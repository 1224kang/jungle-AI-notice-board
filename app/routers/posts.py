from fastapi import APIRouter, Depends, HTTPException

from app.routers.comments import write_comments
from app.schemas.comments import CommentRes
from app.schemas.posts import PostListRes, PostRes, PostsCreate
from app.services.posts_service import PostsService, get_posts_service

posts = APIRouter(prefix="/api/posts")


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
