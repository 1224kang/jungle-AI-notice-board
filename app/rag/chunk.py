from dataclasses import dataclass

from app.schemas.rag import RagDocument

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
SHORT_COMMENT = 20


@dataclass(frozen=True)
class RagChunk:
    post_id: int
    title: str
    chunk: str
    chunk_num: int

    @property
    def is_comment(self) -> bool:
        # 저장된 text의 첫 줄은 코드에서 붙인다. 사용자 본문 안의 "댓글:"과 구분한다.
        return self.chunk.startswith("댓글:\n")


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """본문 길이를 제한하되 문단, 문장, 단어 순서로 가까운 경계를 찾는다."""
    if not 0 <= overlap < size:
        raise ValueError("겹침은 0 이상, 청크 크기 미만이어야 합니다.")
    parts = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                cut = text.rfind(sep, start + max(size // 2, overlap), end)
                if cut >= 0:
                    end = cut + len(sep)
                    break
        if part := text[start:end].strip():
            parts.append(part)
        if end == len(text):
            break
        start = end - overlap
    return parts


def group_comments(comments: list[str]) -> list[str]:
    """짧은 댓글은 앞 댓글에, 글 시작의 짧은 댓글은 다음 댓글에 묶는다."""
    groups = []
    pending = []
    for comment in comments:
        text = comment.strip()
        if not text:
            continue
        if len(text) < SHORT_COMMENT:
            if groups:
                groups[-1].append(text)
            else:
                pending.append(text)
        else:
            groups.append([*pending, text])
            pending = []
    if pending:
        groups.append(pending)
    return ["\n".join(group) for group in groups]


def document_to_chunks(document: RagDocument) -> list[RagChunk]:
    header = f"제목: {document.title}"
    if document.tags:
        header += f"\n태그: {', '.join(document.tags)}"
    author = f"작성자: {document.author}\n" if document.author else ""
    texts = [f"{header}\n{author}본문: {part}" for part in split_text(document.text)]
    for group in group_comments(document.comments):
        texts.extend(f"댓글:\n{header}\n{part}" for part in split_text(group))
    return [RagChunk(document.post_id, document.title, text, i) for i, text in enumerate(texts)]
