"""테스트용 가짜 임베딩. API를 부르지 않고, 같은 텍스트면 항상 같은 벡터를 만든다."""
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
