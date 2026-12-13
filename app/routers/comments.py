from fastapi import APIRouter, Depends, HTTPException

from app.schemas.comments import CommentRes, CommentsCreate
from app.services.posts_service import PostsService, get_posts_service

comments = APIRouter(prefix="/api/comments")


@comments.post("/", tags=["comments"], response_model=CommentRes)
def write_comments(
    id: int, req: CommentsCreate, service: PostsService = Depends(get_posts_service)
):
    comment = service.write_comments(id, req)
    if comment is None:
        raise HTTPException(status_code=404, detail="게시글을 찾을 수 없습니다.")
    return comment
