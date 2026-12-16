from collections import Counter

from app.rag.chunk import RagChunk

TOP_K = 5
MIN_SCORE = 0.55
MAX_PER_POST = 2


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def search(
    query_vector: list[float],
    index: list[tuple[RagChunk, list[float]]],
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
    *,
    rewritten_vector: list[float] | None = None,
    max_per_post: int = MAX_PER_POST,
    body_only: bool = False,
) -> list[tuple[float, RagChunk]]:
    """정규화된 벡터끼리 비교한다. 글별 제한을 적용한 뒤 상위 K개를 채운다."""
    scored = []
    for chunk, vector in index:
        if body_only and chunk.is_comment:
            continue
        score = dot(query_vector, vector)
        if rewritten_vector is not None:
            score = max(score, dot(rewritten_vector, vector))
        if score >= min_score:
            scored.append((score, chunk))

    counts = Counter()
    results = []
    for score, chunk in sorted(scored, key=lambda pair: pair[0], reverse=True):
        if len(results) >= top_k:
            break
        if counts[chunk.post_id] < max_per_post:
            counts[chunk.post_id] += 1
            results.append((score, chunk))
    return results
