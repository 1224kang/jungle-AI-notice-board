from app.db import Base
from datetime import datetime

from sqlalchemy import String, Text, DateTime, Float, func, Table, ForeignKey, Column, UniqueConstraint
from sqlalchemy.dialects.postgresql import ARRAY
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
    body: Mapped[str]=mapped_column(Text)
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
    body: Mapped[str]=mapped_column(Text)
    created_at: Mapped[datetime]=mapped_column(DateTime(),server_default=func.now())

    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id"))
    post: Mapped["Posts"] = relationship(back_populates="comments")


# RAG 4단계(저장)에서 쓰는 테이블: 청크 하나와 그 임베딩 벡터를 한 행에 저장해요.
#   자세한 설명은 app/rag/store.py 맨 위에 있어요.
class ChunkEmbeddings(Base):
    __tablename__="chunk_embeddings"
    # 게시글 하나 안에서 같은 번호의 청크는 하나만 있어야 해요
    __table_args__=(UniqueConstraint("post_id","chunk_num"),)

    id: Mapped[int]=mapped_column(primary_key=True)
    # 게시글이 지워지면 그 게시글의 청크도 DB가 알아서 같이 지워요 (ondelete="CASCADE")
    post_id: Mapped[int]=mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), index=True)
    chunk_num: Mapped[int]
    title: Mapped[str]=mapped_column(String(100))
    text: Mapped[str]=mapped_column(Text)
    # 임베딩할 때 보낸 글의 지문(sha256). 글이 바뀌었는지 비교하는 데만 써요
    text_hash: Mapped[str]=mapped_column(String(64))
    # 벡터(숫자 768개). PostgreSQL의 배열 타입 double precision[]으로 저장돼요
    embedding: Mapped[list[float]]=mapped_column(ARRAY(Float))
