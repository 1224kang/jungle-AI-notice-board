from pydantic import BaseModel, ConfigDict, Field
from datetime import datetime

class CommentsBase(BaseModel):
    author: str=Field(min_length=1, max_length=20)
    body: str=Field(min_length=1, max_length=255)

class CommentsCreate(CommentsBase):
    pass

class CommentRes(CommentsBase):
    id:int
    created_at:datetime

