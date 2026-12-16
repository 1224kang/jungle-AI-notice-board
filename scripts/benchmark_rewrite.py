"""Gemini API 유료 사용량 발생. python -m scripts.benchmark_rewrite"""
import json
from datetime import datetime
from statistics import median
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

from fastapi import HTTPException

from app.rag import rewrite
from app.rag.chunk import RagChunk, document_to_chunks
from app.rag.embedding.embedding import BATCH_SIZE, EMBEDDING_DIMENSION, EMBEDDING_MODEL, embed_chunks, embed_texts, query_input
from app.rag.generate import GENERATION_MODEL, generate_answer
from app.rag.search import search
from scripts.eval_rag import documents

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "rewrite-benchmark"
QUESTIONS = [
    ("레이지로드가 뭐야?", 37, "페이지 폴트 때 파일에서 읽도록"),
    ("점심 메뉴 추천해줘", None, None),
    ("TCP 연결은 왜 세 번 확인해?", 38, "서버는 자기 응답이 도착했는지"),
]


def load_vectors():
    rows = []
    for filename in ("seed_posts.json", "eval_rag_examples.json"):
        rows.extend(json.loads((ROOT / "scripts" / filename).read_text(encoding="utf-8")))
    chunks = [c for d in documents(rows) for c in document_to_chunks(d)]
    index = []
    for i in range(0, len(chunks), BATCH_SIZE):
        path = OUT / f"index{i}.json"
        batch = chunks[i:i + BATCH_SIZE]
        if not path.exists():
            path.write_text(json.dumps([(vars(c), v) for c, v in embed_chunks(batch)], ensure_ascii=False))
        saved = [(RagChunk(**c), v) for c, v in json.loads(path.read_text())]
        if [c for c, _ in saved] != batch or any(len(v) != EMBEDDING_DIMENSION for _, v in saved):
            raise ValueError("시드 또는 벡터가 변경됐습니다. 새 출력 폴더를 사용하세요.")
        index.extend(saved)
    return index


def always_search(question, index):
    """이전 방식은 재작성 후 원문과 확장문을 한 묶음으로 임베딩했다."""
    expanded = rewrite.rewrite_query(question)
    if expanded:
        try:
            original, rewritten = embed_texts([query_input(question), query_input(expanded)])
            return search(original, index, rewritten_vector=rewritten)
        except (HTTPException, KeyError, ValueError, TypeError):
            pass
    return search(rewrite.embed_query(question), index)


def measure(index, case, mode):
    question, gold, phrase = case
    details = {"rewrite_called": False}
    original_rewrite = rewrite.rewrite_query

    def timed_rewrite(text):
        start = perf_counter()
        expanded = original_rewrite(text)
        details.update(rewrite_called=True, rewrite=expanded, rewrite_s=round(perf_counter()-start, 4))
        return expanded

    with patch.object(rewrite.settings, "rag_query_rewrite", mode != "off"), \
         patch.object(rewrite, "rewrite_query", timed_rewrite):
        start = perf_counter()
        hits = always_search(question, index) if mode == "always" else rewrite.search_question(question, index)
        retrieved = perf_counter()
        answer = generate_answer(question, hits) if hits else None
        end = perf_counter()
    ids = {c.post_id for _, c in hits}
    sources = []
    if answer and answer.answerable and answer.answer.strip():
        sources = [i for i in dict.fromkeys(answer.source_ids) if i in ids]
    return dict(question=question, mode=mode, **details,
                search_s=round(retrieved-start, 4), total_s=round(end-start, 4),
                hits=[dict(id=c.post_id, title=c.title, chunk=c.chunk_num, score=round(score, 5)) for score,c in hits],
                rank=next((n for n, (_,c) in enumerate(hits,1) if c.post_id == gold and phrase in c.chunk), None),
                sources=sources, answer=answer.answer if sources else "근거 부족")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    index = load_vectors()
    folder = OUT / datetime.now().strftime("comparison-%Y%m%d-%H%M%S")
    folder.mkdir()
    print(folder, EMBEDDING_MODEL, GENERATION_MODEL, len(index))
    modes = ["off", "always", "fallback"]
    trials = []
    for r in range(3):
        for n, case in enumerate(QUESTIONS):
            offset = (r+n) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                errors = []
                for attempt in range(3):
                    start = perf_counter()
                    try:
                        record = measure(index, case, mode)
                        break
                    except HTTPException as error:
                        errors.append(dict(status=error.status_code, seconds=round(perf_counter()-start, 4)))
                        print("retry", str(error))
                        if attempt == 2:
                            raise
                        sleep(62 if error.status_code == 429 else 5)
                trials.append(dict(round=r+1, errors=errors, **record))
                (folder/"results.json").write_text(json.dumps(trials, ensure_ascii=False, indent=2))
                print(r, n, mode, record.get("rewrite"), record["search_s"], record["total_s"], record["rank"], record["sources"])
    for mode in modes:
        rows = [t for t in trials if t["mode"] == mode]
        print(mode, "median", median(t["search_s"] for t in rows), median(t["total_s"] for t in rows))


if __name__ == "__main__":
    main()
