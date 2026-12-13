from app.db import Base
from datetime import datetime

from sqlalchemy import String, DateTime, func, Table, ForeignKey, Column
from sqlalchemy.orm import Mapped,mapped_column,relationship

post_tags=Table(
    "post_tags",
    Base.metadata,
    Column("post_id",ForeignKey("posts.id"),primary_key=True),
    Column("tag_id",ForeignKey("tags.id"),primary_key=True)
)

class Posts(Base):
    __tablename__="posts"

    id: Mapped[int]=mapped_column(primary_key=True)
    title: Mapped[str]=mapped_column(String(100))
    body: Mapped[str]=mapped_column(String(255))
    author: Mapped[str]=mapped_column(String(20))
    tags: Mapped[list["Tags"]]=relationship(secondary=post_tags)
    created_at: Mapped[datetime]=mapped_column(DateTime(),server_default=func.now())

    comments: Mapped[list["Comments"]] = relationship(
        back_populates="post", cascade="all, delete-orphan"
    )

class Tags(Base):
    __tablename__="tags"

    id:Mapped[int]=mapped_column(primary_key=True)
    name:Mapped[str]=mapped_column(unique=True)

class Comments(Base):
    __tablename__="comments"

    id: Mapped[int]=mapped_column(primary_key=True)
    author: Mapped[str]=mapped_column(String(20))
    body: Mapped[str]=mapped_column(String(255))
    created_at: Mapped[datetime]=mapped_column(DateTime(),server_default=func.now())

    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id"))
    post: Mapped["Posts"] = relationship(back_populates="comments")

