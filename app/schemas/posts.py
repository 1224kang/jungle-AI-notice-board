from datetime import datetime

from pydantic import BaseModel, Field
from app.schemas.comments import CommentRes

class PostsBase(BaseModel):
    title: str=Field(min_length=1, max_length=100)
    body: str=Field(min_length=1, max_length=255)
    author: str=Field(min_length=1, max_length=20)
    tags: list[str]

class PostsCreate(PostsBase):
    pass

class PostListRes(PostsBase):
    id: int
    created_at: datetime

class PostRes(PostListRes):
    comments:list[CommentRes]

