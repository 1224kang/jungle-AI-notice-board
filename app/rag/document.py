from app.models.models import Posts
from app.schemas.rag import RagDocument


def post_to_document(post: Posts) -> RagDocument:
    """본문과 댓글의 경계를 보존하고, 같은 글은 항상 같은 순서로 색인한다."""
    return RagDocument(
        post_id=post.id,
        title=post.title,
        author=post.author,
        tags=sorted(tag.name for tag in post.tags),
        text=post.body,
        comments=[c.body for c in sorted(post.comments, key=lambda c: c.id)],
    )
