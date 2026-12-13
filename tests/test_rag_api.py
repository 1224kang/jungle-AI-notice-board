"""POST /api/rag/ask 테스트.  pytest tests/test_rag_api.py -v

app.config["EMBEDDER"], ["LLM"]에 가짜를 넣어 실제 API를 부르지 않는다.
"""
import numpy as np
import pytest

from app import create_app
from db import posts_repo as repo
from db.database import connect
from services.llm import LLMError
from services.rag import NO_EVIDENCE_ANSWER
from services.vector_store import save_chunks
from tests.fakes import FakeLLM, StubEmbedder

MODEL = "fake-embedding"


def make_client(tmp_path, llm=None, query_vec=(1, 0)):
    db_path = str(tmp_path / "api.db")
    app = create_app({
        "DATABASE": db_path,
        "TESTING": True,
        "EMBEDDER": StubEmbedder(query_vec, model=MODEL),
        "LLM": llm or FakeLLM("스레드는 메모리를 공유합니다 (#1)"),
    })
    conn = connect(db_path)
    pid = repo.create_post(conn, "프로세스와 스레드", "문맥 교환 비용", "student01", ["운영체제"])
    save_chunks(conn, [{"post_id": pid, "chunk_idx": 0, "title": "프로세스와 스레드", "text": "문맥 교환 비용"}],
                np.array([[1, 0]], dtype=np.float32), MODEL)
    conn.commit()
    conn.close()
    return app.test_client(), app.config["LLM"]


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)[0]


def test_ask_ok(client):
    res = client.post("/api/rag/ask", json={"question": "스레드가 뭐야?"})
    assert res.status_code == 200
    assert res.get_json() == {
        "answer": "스레드는 메모리를 공유합니다 (#1)",
        "sources": [{"id": 1, "title": "프로세스와 스레드"}],
    }


def test_ask_no_evidence_is_200_with_empty_sources(tmp_path):
    client, llm = make_client(tmp_path, query_vec=(0, 1))  # 저장된 벡터 [1, 0]과 직각 → 점수 0
    res = client.post("/api/rag/ask", json={"question": "오늘 점심 뭐 먹지?"})
    assert res.status_code == 200
    assert res.get_json() == {"answer": NO_EVIDENCE_ANSWER, "sources": []}
    assert llm.calls == 0


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "   "}, {}, {"question": "a" * 501}])
def test_ask_invalid_question_is_400(client, body):
    res = client.post("/api/rag/ask", json=body)
    assert res.status_code == 400
    assert res.get_json()["error"]["code"] == "VALIDATION_ERROR"


def test_ask_non_json_body_is_400(client):
    res = client.post("/api/rag/ask", data="question", content_type="text/plain")
    assert res.status_code == 400
    assert res.get_json()["error"]["code"] == "INVALID_JSON"


def test_ask_llm_error_is_502(tmp_path):
    client, _ = make_client(tmp_path, llm=FakeLLM(error=LLMError("한도 초과")))
    res = client.post("/api/rag/ask", json={"question": "스레드가 뭐야?"})
    assert res.status_code == 502
    assert res.get_json()["error"]["code"] == "LLM_ERROR"
