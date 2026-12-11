"""게시글/댓글 API (Spring의 Controller 역할)."""
from flask import Blueprint, jsonify, request

from db import posts_repo as repo
from db.database import get_db
from errors import ApiError
from schemas import CommentCreate, PostCreate

bp = Blueprint("posts", __name__, url_prefix="/api/posts")


def _json_body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError(400, "INVALID_JSON", "요청 본문은 JSON 객체여야 합니다.")
    return data


def _ensure_post(post_id: int) -> None:
    if not repo.post_exists(get_db(), post_id):
        raise ApiError(404, "POST_NOT_FOUND", f"{post_id}번 게시글을 찾을 수 없습니다.")


@bp.get("")
def list_posts():
    tag = request.args.get("tag", "").strip() or None
    q = request.args.get("q", "").strip() or None
    posts = repo.list_posts(get_db(), tag=tag, q=q)
    return jsonify({"count": len(posts), "posts": posts})


@bp.get("/<int:post_id>")
def get_post(post_id: int):
    post = repo.get_post(get_db(), post_id)
    if post is None:
        raise ApiError(404, "POST_NOT_FOUND", f"{post_id}번 게시글을 찾을 수 없습니다.")
    return jsonify(post)


@bp.post("")
def create_post():
    data = PostCreate.model_validate(_json_body())
    db = get_db()
    post_id = repo.create_post(db, **data.model_dump())
    db.commit()
    return jsonify(repo.get_post(db, post_id)), 201


@bp.post("/<int:post_id>/comments")
def create_comment(post_id: int):
    _ensure_post(post_id)
    data = CommentCreate.model_validate(_json_body())
    db = get_db()
    comment = repo.add_comment(db, post_id, data.author, data.body)
    db.commit()
    return jsonify(comment), 201
