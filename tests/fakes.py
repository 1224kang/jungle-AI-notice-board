"""테스트용 가짜 임베딩과 가짜 LLM. 실제 API를 부르지 않는다.

FakeEmbedder  같은 텍스트면 항상 같은 벡터 (색인 테스트용)
StubEmbedder  어떤 텍스트든 정해 준 벡터 하나 (검색 점수를 손으로 맞추는 테스트용)
FakeLLM       ask_llm 대신 쓰는 가짜. 받은 prompt/system을 기록하고 정해 둔 답을 돌려준다.
"""
import hashlib

import numpy as np


class FakeEmbedder:
    model = "fake-embedding"

    def __init__(self, dim: int = 8):
        self.dim = dim
        self.calls = 0  # 몇 번 불렸는지 (불필요한 API 호출을 안 하는지 확인용)

    def embed(self, texts: list[str], task: str = "document") -> np.ndarray:
        self.calls += 1
        rows = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "little")
            rows.append(np.random.default_rng(seed).normal(size=self.dim))
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), self.dim)


class StubEmbedder:
    """embed()가 항상 같은 벡터를 돌려준다. 질문 벡터를 직접 정해서 검색 결과를 예측하기 위해 쓴다."""

    def __init__(self, vector, model: str = "fake-embedding"):
        self.vector = np.asarray(vector, dtype=np.float32)
        self.model = model
        self.calls = 0
        self.last_task = None

    def embed(self, texts: list[str], task: str = "document") -> np.ndarray:
        self.calls += 1
        self.last_task = task
        return np.tile(self.vector, (len(texts), 1))


class FakeLLM:
    """ask_llm(prompt, system=...)과 같은 모양으로 호출된다."""

    def __init__(self, answer: str = "가짜 답변입니다.", error: Exception | None = None):
        self.answer = answer
        self.error = error
        self.calls = 0
        self.last_prompt = None
        self.last_system = None

    def __call__(self, prompt: str, system: str | None = None, **kwargs) -> str:
        self.calls += 1
        self.last_prompt = prompt
        self.last_system = system
        if self.error:
            raise self.error
        return self.answer
