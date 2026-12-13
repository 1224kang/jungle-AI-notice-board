from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db import get_db
from app.models.models import Comments, Posts, Tags
from app.schemas.rag import RagQuestion, RagRes


class RagService:
    def __init__(self, db: Session):
        self.db = db

    def ask_rag(self, req: RagQuestion) -> RagRes | None:
        post = self.db.get(Posts, id)
        if post is None:
            return None

        return PostRes(
            id=post.id,
            created_at=post.created_at,
            title=post.title,
            body=post.body,
            author=post.author,
            tags=[tag.name for tag in post.tags],
            comments=[
                CommentRes(
                    id=comment.id,
                    author=comment.author,
                    body=comment.body,
                    created_at=comment.created_at,
                )
                for comment in post.comments
            ],
        )

def rag_service(db: Session = Depends(get_db)) -> RagService:
    return RagService(db)
