import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import func, select, tuple_

from app.db import Base, SessionLocal
from app.models.models import Comments, Posts, Tags


def seed_posts() -> None:
    data_path = Path(__file__).with_name("seed_posts.json")
    entries = json.loads(data_path.read_text(encoding="utf-8"))
    post_keys = [(entry["author"], entry["title"]) for entry in entries]

    with SessionLocal.begin() as db:
        connection = db.connection()
        # Keep simultaneous seed runs from checking the same set of missing posts.
        if connection.dialect.name == "postgresql":
            db.execute(select(func.pg_advisory_xact_lock(160030)))
        elif connection.dialect.name == "sqlite":
            connection.exec_driver_sql("BEGIN IMMEDIATE")
        Base.metadata.create_all(bind=connection)

        existing_posts = {
            (author, title)
            for author, title in db.execute(
                select(Posts.author, Posts.title).where(
                    tuple_(Posts.author, Posts.title).in_(post_keys)
                )
            )
        }
        tag_names = {name for entry in entries for name in entry["tags"]}
        tags = {
            tag.name: tag
            for tag in db.scalars(select(Tags).where(Tags.name.in_(tag_names)))
        }

        inserted = 0
        for entry in entries:
            key = (entry["author"], entry["title"])
            if key in existing_posts:
                continue

            post = Posts(
                title=entry["title"],
                body=entry["body"],
                author=entry["author"],
                created_at=datetime.fromisoformat(entry["created_at"]),
            )
            for name in dict.fromkeys(entry["tags"]):
                if name not in tags:
                    tags[name] = Tags(name=name)
                post.tags.append(tags[name])
            for comment in entry["comments"]:
                post.comments.append(
                    Comments(
                        author=comment["author"],
                        body=comment["body"],
                        created_at=datetime.fromisoformat(comment["created_at"]),
                    )
                )

            db.add(post)
            existing_posts.add(key)
            inserted += 1

        total = db.scalar(select(func.count()).select_from(Posts))

    print(f"새로 저장한 게시글 {inserted}개, DB 전체 게시글 {total}개")


if __name__ == "__main__":
    seed_posts()
