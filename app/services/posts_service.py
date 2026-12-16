from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db import get_db
from app.models.models import Comments, Posts, Tags
from app.schemas.comments import CommentRes, CommentsCreate
from app.schemas.posts import PostListRes, PostRes, PostsCreate


class PostsService:
    def __init__(self, db: Session):
        self.db = db

    def create(self, req: PostsCreate) -> Posts:
        post = Posts(title=req.title, body=req.body, author=req.author)

        tag_names = list(dict.fromkeys(req.tags))
        if tag_names:
            stmt = select(Tags).where(Tags.name.in_(tag_names))
            existing_tags = {tag.name: tag for tag in self.db.scalars(stmt)}
            for name in tag_names:
                tag = existing_tags.get(name)
                if tag is None:
                    tag = Tags(name=name)
                post.tags.append(tag)

        self.db.add(post)
        self.db.commit()
        self.db.refresh(post)
        return post

    def get_posts(self) -> list[PostListRes]:
        stmt = select(Posts).options(selectinload(Posts.tags)).order_by(Posts.id)
        return [
            PostListRes(
                id=post.id,
                created_at=post.created_at,
                title=post.title,
                body=post.body,
                author=post.author,
                tags=[tag.name for tag in post.tags],
            )
            for post in self.db.scalars(stmt)
        ]

    def get_post(self, id: int) -> PostRes | None:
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

    def write_comments(self, id: int, req: CommentsCreate) -> Comments | None:
        if self.db.get(Posts, id) is None:
            return None

        comment = Comments(post_id=id, author=req.author, body=req.body)
        self.db.add(comment)
        self.db.commit()
        self.db.refresh(comment)
        return comment


def get_posts_service(db: Session = Depends(get_db)) -> PostsService:
    return PostsService(db)
