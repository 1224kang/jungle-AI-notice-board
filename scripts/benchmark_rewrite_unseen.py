"""원문 검색이 놓치는 질문에서 질문 재작성이 실제로 도움이 되는지 잰다.

Gemini API 사용량 발생. python -m scripts.benchmark_rewrite_unseen

- 정답 글은 영어 용어(throttle, idempotency 등)와 구체적인 상황으로 쓰여 있고,
  질문은 한글 음차·번역어로 정의를 묻는다. ('레이지로드' 글과 같은 구조)
- 답이 없는 질문 2개로 재작성이 엉뚱한 글을 끌어오는지도 본다.
- 조건
  original    : 질문 원문으로 검색 (질문마다 1회, 결정적)
  rewrite_ex  : 지금 프롬프트(레이지로드 예시 포함)로 재작성한 문장으로 검색
  rewrite_noex: 예시 줄만 뺀 프롬프트로 재작성한 문장으로 검색
- 재작성 조건은 원문 결과와 상관없이 항상 재작성한다.
  실제 서비스(실패 시에만 재작성, 시간 제한 8초)의 결과는 요약에서 계산한다.
"""
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

from fastapi import HTTPException

from app.rag.chunk import RagChunk, document_to_chunks
from app.rag.embedding.embedding import BATCH_SIZE, EMBEDDING_DIMENSION, embed_chunks, embed_query
from app.rag.gemini_client import gemini_post
from app.rag.generate import GENERATION_MODEL
from app.rag.search import MAX_PER_POST, MIN_SCORE, search
from scripts.eval_rag import documents

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "rewrite-miss"
PROD_TIMEOUT = 8  # app/rag/rewrite.py의 시간 제한
FILES = ("seed_posts.json", "eval_rag_examples.json", "eval_rewrite_unseen.json")

# app/rag/rewrite.py의 rewrite_query()와 같은 프롬프트. NOEX는 마지막 예시 줄만 뺐다.
BASE = (
    "질문을 게시판 검색용 한 줄로 바꾸세요. 같은 의미의 한영 표기와 약어만 덧붙이세요. "
    "새 개념, 정답, 설명은 추가하지 마세요. 확장이 필요 없으면 원문만 반환하세요."
)
PROMPTS = {"rewrite_ex": BASE + " 예시: 레이지로드 → 레이지로드 lazy loading 지연 로딩", "rewrite_noex": BASE}

# (질문, 프롬프트 예시에 있나, 정답 글 번호, 정답 구절). 정답 글이 없으면 None
QUESTIONS = [
    ("레이지로드가 뭐야?", True, 37, "페이지 폴트 때 파일에서 읽도록"),
    ("쓰로틀링이 뭐야?", False, 39, "trailing 옵션을 켜야"),
    ("멱등성이 뭐야?", False, 40, "이미 처리한 키가 다시 오면"),
    ("카피 온 라이트가 뭐야?", False, 41, "쓰려고 할 때만 그 페이지를 복사"),
    ("엔 플러스 원 문제가 뭐야?", False, 42, "글마다 작성자를 따로 조회"),
    ("코스 에러는 왜 나?", False, 43, "CORSMiddleware를 추가"),
    ("댕글링 포인터가 뭐야?", False, 44, "free 직후 포인터를 NULL로"),
    ("티엘비가 뭐야?", False, 45, "최근 변환 결과를 작은 캐시에"),
    ("호이스팅이 뭐야?", False, 46, "함수 맨 위로 끌어올려져"),
    ("바쁜 대기가 뭐야?", False, 47, "할 일이 없어도 CPU를 차지"),
    ("기아 상태가 뭐야?", False, 48, "aging을 넣으면"),
    ("점심 메뉴 추천해줘", False, None, None),
    ("내일 날씨 어때?", False, None, None),
]
ROUNDS = 3


def load_index():
    rows = []
    for name in FILES:
        rows.extend(json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8")))
    chunks = [c for d in documents(rows) for c in document_to_chunks(d)]
    index = []
    for i in range(0, len(chunks), BATCH_SIZE):
        path = OUT / f"index{i}.json"
        batch = chunks[i:i + BATCH_SIZE]
        if not path.exists():
            path.write_text(json.dumps([(vars(c), v) for c, v in retry(lambda: embed_chunks(batch))], ensure_ascii=False))
        saved = [(RagChunk(**c), v) for c, v in json.loads(path.read_text())]
        if [c for c, _ in saved] != batch or any(len(v) != EMBEDDING_DIMENSION for _, v in saved):
            raise ValueError("글 또는 벡터가 바뀌었습니다. logs/rewrite-unseen를 지우고 다시 실행하세요.")
        index.extend(saved)
    return rows, index


def retry(call):
    for attempt in range(4):
        try:
            return call()
        except HTTPException as error:
            if attempt == 3:
                raise
            print("retry", error.status_code)
            sleep(62 if error.status_code == 429 else 5)


def rewrite(prompt, question):
    start = perf_counter()
    body = {
        "systemInstruction": {"parts": [{"text": prompt}]},
        "contents": [{"role": "user", "parts": [{"text": question}]}],
        "generationConfig": {"temperature": 0},
    }
    result = retry(lambda: gemini_post(f"{GENERATION_MODEL}:generateContent", body, timeout=30))
    parts = result["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    return text, round(perf_counter() - start, 3)


def evaluate(index, text, gold, phrase, vector=None):
    vector = vector or retry(lambda: embed_query(text))
    hits = search(vector, index, min_score=MIN_SCORE, max_per_post=MAX_PER_POST)
    result = dict(hit_count=len(hits), top=[dict(id=c.post_id, score=round(s, 4)) for s, c in hits[:3]])
    if gold is None:
        return dict(found=None, rank=None, gold_score=None, **result)
    # 문턱과 상관없이 정답 구절이 든 청크의 점수도 기록한다.
    gold_score = max(sum(a * b for a, b in zip(vector, v)) for c, v in index if c.post_id == gold and phrase in c.chunk)
    rank = next((n for n, (_, c) in enumerate(hits, 1) if c.post_id == gold and phrase in c.chunk), None)
    return dict(found=rank is not None, rank=rank, gold_score=round(gold_score, 4), **result)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, index = load_index()
    for _, _, gold, phrase in QUESTIONS:
        assert gold is None or phrase in json.dumps(rows[gold - 1], ensure_ascii=False), (gold, phrase)
    folder = OUT / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    folder.mkdir()
    print(folder, len(rows), "posts", len(index), "chunks")
    originals = {}
    for question, _, gold, phrase in QUESTIONS:
        vector = retry(lambda: embed_query(question))
        originals[question] = evaluate(index, question, gold, phrase, vector)
        print("original", question, originals[question]["found"], originals[question]["gold_score"], originals[question]["hit_count"])
    trials = []
    for r in range(ROUNDS):
        for question, in_prompt, gold, phrase in QUESTIONS:
            record = dict(round=r + 1, question=question, in_prompt=in_prompt, original=originals[question])
            for name, prompt in PROMPTS.items():
                text, seconds = rewrite(prompt, question)
                record[name] = dict(text=text, rewrite_s=seconds, **evaluate(index, text, gold, phrase))
            trials.append(record)
            (folder / "results.json").write_text(json.dumps(trials, ensure_ascii=False, indent=2))
            print(r + 1, question, *(f"{k}={record[k]['found']}/{record[k]['hit_count']}({record[k]['gold_score']})" for k in ("rewrite_ex", "rewrite_noex")),
                  record["rewrite_ex"]["rewrite_s"], "|", record["rewrite_ex"]["text"], "|", record["rewrite_noex"]["text"])
    summarize(trials)


def summarize(trials):
    print("\n질문 | 원문 | 재작성(예시) | 재작성(예시 없음) | 실제 서비스(실패 시·8초) | 재작성 시간")
    for question in dict.fromkeys(t["question"] for t in trials):
        rows = [t for t in trials if t["question"] == question]
        orig = rows[0]["original"]
        if orig["found"] is None:
            cell = lambda k: f"오답 {sum(r[k]['hit_count'] > 0 for r in rows)}/{len(rows)}"
            prod = f"오답 {sum(r['rewrite_ex']['hit_count'] > 0 and r['rewrite_ex']['rewrite_s'] <= PROD_TIMEOUT for r in rows)}/{len(rows)}" if orig["hit_count"] == 0 else "원문 오답"
        else:
            cell = lambda k: f"{sum(r[k]['found'] for r in rows)}/{len(rows)}"
            prod = "원문 적중" if orig["found"] else f"{sum(r['rewrite_ex']['found'] and r['rewrite_ex']['rewrite_s'] <= PROD_TIMEOUT for r in rows)}/{len(rows)}"
        seconds = sorted(r["rewrite_ex"]["rewrite_s"] for r in rows)
        print(question, "|", "적중" if orig["found"] else ("-" if orig["found"] is None else f"놓침({orig['gold_score']})"),
              "|", cell("rewrite_ex"), "|", cell("rewrite_noex"), "|", prod, "|", seconds[len(seconds) // 2])


if __name__ == "__main__":
    main()
