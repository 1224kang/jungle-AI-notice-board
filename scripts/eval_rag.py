"""시드 기반 오프라인 검색 비교. 실행: python -m scripts.eval_rag

동일한 문자 2-gram 코사인 점수로 청킹과 순위 정책만 비교한다.
Gemini 점수 문턱은 적용하지 않으며, 정답 글의 근거 구절이 상위 5개 안에 있어야 성공이다.
"""
import json
import math
from collections import Counter
from pathlib import Path

from app.rag.chunk import RagChunk, document_to_chunks
from app.rag.search import TOP_K, search
from app.schemas.rag import RagDocument

# 번호는 DB의 기본 키가 아니라 seed_posts.json에서 1부터 센 순번이다.
CASES = [
    ("BFS 방문 표시는 큐에 언제 해야 하나요?", 2, "넣는 순간 방문 표시"),
    ("프로세스와 스레드의 스택과 힙은 어떻게 공유하나요?", 3, "힙은 같은 프로세스에서 공유"),
    ("브라우저에서 DNS 질의는 항상 발생하나요?", 7, "유효한 캐시"),
    ("TCP에서 send와 recv 호출 단위가 다른 이유는?", 15, "바이트 스트림"),
    ("발표 자료 링크를 공유하려면 권한은 어떻게 설정하나요?", 31, "링크가 있는 모든 사용자 보기"),
]


def baseline(doc):
    lines = [f"제목: {doc.title}", f"작성자: {doc.author}"]
    if doc.tags:
        lines.append(f"태그: {', '.join(doc.tags)}")
    lines.append(f"본문: {doc.text}")
    if doc.comments:
        lines.append("댓글:")
        lines.extend(f"- {comment}" for comment in doc.comments)
    text = "\n".join(lines)
    start = 0
    number = 0
    while start < len(text):
        end = start + 100
        if end < len(text):
            space = text.rfind(" ", start + 50, end)
            if space != -1:
                end = space
        part = text[start:end]
        if not part.startswith("제목:"):
            part = f"제목: {doc.title}\n{part}"
        yield RagChunk(doc.post_id, doc.title, part, number)
        if end >= len(text):
            break
        start = end - 20
        number += 1


def vector(text):
    text = "".join(text.lower().split())
    counts = Counter(zip(text, text[1:]))
    norm = math.hypot(*counts.values())
    return {key: value / norm for key, value in counts.items()}


def documents(seed):
    return [
        RagDocument(post_id=i, title=p["title"], author=p["author"], tags=p["tags"],
                    text=p["body"], comments=[c["body"] for c in p["comments"]])
        for i, p in enumerate(seed, 1)
    ]


def rank(index, question, cap, expansion=None):
    # 각 축은 원문 또는 고정 확장문과의 코사인 점수다. 실제 검색 함수로 순위를 합친다.
    queries = [vector(question), vector(expansion or "")]
    scores = [(c, [sum(v * x.get(k, 0) for k, v in q.items()) for q in queries]) for c, x in index]
    return search([1, 0], scores, min_score=0, max_per_post=cap,
                  rewritten_vector=[0, 1] if expansion else None)


def compare_questions(seed):
    # seo-dongyeon/develop 73a15cd의 seed_data.py에서 평가용 글 2개만 발췌.
    # 실제 Gemini 재작성 결과가 아닌 고정 동의어로 확장의 효과를 분리한다.
    extra = json.loads(Path(__file__).with_name("eval_rag_examples.json").read_text(encoding="utf-8"))
    cases = [
        ("레이지로드가 뭐야?", "레이지로드 lazy loading 지연 로딩", "페이지 폴트 때 파일에서 읽도록"),
        ("점심 메뉴 추천해줘", None, None),
        ("TCP 연결은 왜 세 번 확인해?", "TCP 3-way handshake", "서버는 자기 응답이 도착했는지"),
    ]
    for dataset, rows in [("기본", seed), ("보강", seed + extra)]:
        docs = documents(rows)
        for name, build, cap, expand in [
            ("기존", baseline, TOP_K, False),
            ("구조 분리 + 글당 제한", document_to_chunks, 2, False),
            ("고정 확장 포함", document_to_chunks, 2, True),
        ]:
            index = [(c, vector(c.chunk)) for doc in docs for c in build(doc)]
            for question, expansion, phrase in cases:
                hits = rank(index, question, cap, expansion if expand else None)
                position = "근거 없음"
                if phrase and dataset == "보강":
                    position = next((str(i) for i, (_, c) in enumerate(hits, 1)
                                     if c.post_id > len(seed) and phrase in c.chunk), "상위 5개 밖")
                score, first = hits[0]
                print(f"{dataset} / {name} / {question} / 근거: {position} / "
                      f"최고점: {score:.3f} {first.title if score else '일치 없음'}")


def evaluate():
    seed = json.loads(Path(__file__).with_name("seed_posts.json").read_text(encoding="utf-8"))
    docs = documents(seed)
    for name, build, cap in [("기존", baseline, TOP_K), ("구조 분리", document_to_chunks, TOP_K),
                             ("구조 분리 + 글당 2개", document_to_chunks, 2)]:
        index = [(c, vector(c.chunk)) for doc in docs for c in build(doc)]
        ranks, diversity, lengths = [], [], []
        for question, post_id, phrase in CASES:
            assert any(phrase in c for c in docs[post_id - 1].comments), "시드 근거 확인 필요"
            hits = rank(index, question, cap)
            ranks.append(next((i for i, (_, c) in enumerate(hits, 1)
                               if c.post_id == post_id and phrase in c.chunk), None))
            diversity.append(len({c.post_id for _, c in hits}))
            lengths.append(sum(len(c.chunk) for _, c in hits))
        print(f"{name}: {len(index)}청크, 근거 순위 {ranks}, 상위 {TOP_K}개 적중 "
              f"{sum(r is not None for r in ranks)}/{len(CASES)}, "
              f"평균 글 {sum(diversity)/len(CASES):.1f}개, 평균 근거 {sum(lengths)/len(CASES):.0f}자")

    compare_questions(seed)


if __name__ == "__main__":
    evaluate()
