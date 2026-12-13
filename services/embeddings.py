"""텍스트 → 임베딩 벡터. (구현 완료 - 직접 짤 부분 아님)

Embedder는 두 가지만 가진다.
    .model           : 모델 이름 (chunks.model 컬럼에 저장 → 질문과 같은 모델인지 확인용)
    .embed(texts)    : list[str] → np.ndarray, shape (len(texts), 차원), dtype float32

테스트에서는 API를 부르지 않도록 tests/fakes.py의 FakeEmbedder를 쓴다.
"""
from typing import Protocol

import numpy as np

import config
from services.llm import LLMError, _get_client

BATCH_SIZE = 100  # Gemini는 한 요청에 넣을 수 있는 텍스트 수에 제한이 있다


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str], task: str = "document") -> np.ndarray: ...


class GeminiEmbedder:
    def __init__(self, model: str | None = None):
        self.model = model or config.GEMINI_EMBEDDING_MODEL

    def embed(self, texts: list[str], task: str = "document") -> np.ndarray:
        """task: "document"(색인할 chunk) / "query"(검색 질문).
        Gemini는 용도에 맞춰 벡터를 조금 다르게 만들어 검색 품질이 좋아진다.
        """
        from google.genai import types

        task_type = "RETRIEVAL_QUERY" if task == "query" else "RETRIEVAL_DOCUMENT"
        vectors: list[list[float]] = []
        try:
            for i in range(0, len(texts), BATCH_SIZE):
                resp = _get_client().models.embed_content(
                    model=self.model,
                    contents=texts[i : i + BATCH_SIZE],
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                vectors.extend(e.values for e in resp.embeddings)
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(f"임베딩 호출 실패: {e}") from e
        return np.asarray(vectors, dtype=np.float32)


def get_embedder() -> Embedder:
    return GeminiEmbedder()
