# 청크(RagChunk) -> 벡터(숫자 리스트)
#
# [먼저 알아 둘 것] 임베딩은 Gemini 서버에 글을 보내고 숫자 리스트를 돌려받는 일이에요.
#   보내는 것:   "제목: 16주차 ... 발표 일정"
#   돌려받는 것: [0.012, -0.034, 0.051, ...]   (768개)
#   뜻이 비슷한 글끼리는 이 숫자 리스트도 비슷해져요. 4단계(검색)에서 이걸 비교해요.
#
# 이 파일에서 쓸 것 (실제로 이 프로젝트의 API 키로 호출해서 확인한 값이에요)
#   - 모델: models/gemini-embedding-2
#   - 주소: https://generativelanguage.googleapis.com/v1beta/
#   - API 키: settings.gemini_api_key.get_secret_value()   (config.py)
#   - requests나 httpx는 설치돼 있지 않아요. 파이썬 기본 모듈 urllib.request로 보내면 돼요.
#
# 단계는 4개예요. 한 번에 하나씩, 위에서부터 채우세요.
#   1단계: Gemini에 POST 요청 보내기   (gemini_post)      ← app/rag/gemini_client.py로 옮겼어요
#   2단계: 글 하나 → 벡터 하나          (embed_text)       ← 질문을 임베딩할 때도 이걸 써요
#   3단계: 글 여러 개 → 벡터 여러 개    (embed_texts)      ← 청크가 많을 때
#   4단계: 청크 → (청크, 벡터) 짝        (embed_chunks)

from app.rag.chunk import RagChunk
from app.rag.gemini_client import gemini_post

EMBEDDING_MODEL = "models/gemini-embedding-2"
EMBEDDING_DIMENSION = 768   # 벡터 길이. 기본값은 3072인데, 768로 줄여도 검색에는 충분하고 저장 공간이 1/4이에요
BATCH_SIZE = 20            # 한 번에 보낼 글 개수 (힌트 3-4 참고)


# ──────────────────────────────────────────────
# 1단계: Gemini에 POST 요청 보내기
# ──────────────────────────────────────────────
# → 답변 생성(generate.py)에서도 같은 요청 함수를 써야 해서 app/rag/gemini_client.py의 gemini_post로 옮겼어요.
#   힌트 1-1 ~ 1-3도 그 파일에 같이 옮겨 뒀어요.


# ──────────────────────────────────────────────
# 2단계: 글 하나 → 벡터 하나
# ──────────────────────────────────────────────
# [힌트 2-1] path는 f"{EMBEDDING_MODEL}:embedContent"
#
# [힌트 2-2] body 모양
#   {
#     "content": {"parts": [{"text": 보낼 글}]},
#     "outputDimensionality": EMBEDDING_DIMENSION
#   }
#
# [힌트 2-3] 응답 모양 (실제로 받아 본 모양)
#   {
#     "embedding": {"values": [0.012, -0.034, ...]},
#     "usageMetadata": {...}
#   }
#   이 중 values 리스트만 꺼내서 돌려주면 돼요.
def embed_text(text: str) -> list[float]:
    result = gemini_post(
        f"{EMBEDDING_MODEL}:embedContent",
        {
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": EMBEDDING_DIMENSION,
        },
    )
    return result["embedding"]["values"]


# [추가] 질문 → 벡터
#   질문 앞에 "task: question answering | query: "를 붙여서 임베딩해요.
#   이 모델은 "이 글이 검색 질문이다"라고 알려 주면 질문과 답이 있는 글을 더 가깝게 만들어 줘요.
#   실제 청크 168개로 붙이기 전후를 비교해 봤어요 (가장 높은 점수):
#     | 질문                  | 그냥     | 앞에 붙임 |
#     |-----------------------|----------|-----------|
#     | 최종 발표 어디서 해?  | 0.498 (답이 없는 32번 5번째 청크가 1등) | 0.603 (답이 있는 8번째 청크가 1등) |
#     | 오늘 점심 뭐 먹지?    | 0.550    | 0.507     |
#   붙이지 않으면 관계없는 질문(0.550)이 관련 질문(0.498)보다 점수가 높아서, 기준값으로 거를 수가 없었어요.
def embed_query(question: str) -> list[float]:
    return embed_text(f"task: question answering | query: {question}")


# ──────────────────────────────────────────────
# 3단계: 글 여러 개 → 벡터 여러 개
# ──────────────────────────────────────────────
# 왜 필요한가? 게시글 35개를 CHUNK_SIZE=100으로 자르면 청크가 168개예요 (실제로 세 봤어요).
#   embed_text를 100번 부르면 HTTP 요청이 100번 나가서 느리고, 사용량 제한(429)에 걸리기 쉬워요.
#   batchEmbedContents는 여러 글을 요청 한 번에 보낼 수 있어요.
#
# [힌트 3-1] path는 f"{EMBEDDING_MODEL}:batchEmbedContents"
#
# [힌트 3-2] body 모양: 2단계 body에 "model"을 더한 것을 리스트로 감싸요
#   {
#     "requests": [
#       {"model": EMBEDDING_MODEL, "content": {"parts": [{"text": 글1}]}, "outputDimensionality": EMBEDDING_DIMENSION},
#       {"model": EMBEDDING_MODEL, "content": {"parts": [{"text": 글2}]}, "outputDimensionality": EMBEDDING_DIMENSION},
#       ...
#     ]
#   }
#   texts로 이 리스트를 만드는 건 리스트 컴프리헨션 한 줄이면 돼요.
#
# [힌트 3-3] 응답 모양
#   {"embeddings": [{"values": [...]}, {"values": [...]}, ...]}
#   보낸 순서 그대로 돌아와요. 그러니 texts[0]의 벡터는 embeddings[0]이에요.
#
# [힌트 3-4] 제한이 두 가지 있어요 (둘 다 실제로 보내서 확인했어요)
#   ① 개수 제한: 한 요청에 최대 100개. 101개를 보내면 400 에러
#       ("at most 100 requests can be in one batch")
#   ② 사용량 제한: 묶어서 보내도 글 하나하나가 따로 사용량에 잡혀요.
#       글 100개짜리 요청 한 번에 429 에러("You exceeded your current quota")가 났어요.
#       즉 무료 사용량으로는 1분에 보낼 수 있는 글 개수 자체가 100개보다 적어요.
#
#   그래서 지금 청크 168개를 한 번에 임베딩하면 거의 확실히 실패해요. 이렇게 하세요.
#   - 먼저 글 2~3개로 이 함수가 동작하는지만 확인하세요.
#   - 전체를 돌릴 땐 texts를 작게(예: 20개씩) 나눠 보내고, 429가 나면 잠깐 기다렸다(time.sleep) 다시 보내세요.
#       나누는 방법: range(0, len(texts), 20)으로 시작 위치를 돌면서 texts[i:i + 20]을 보내면 돼요.
#       각 묶음의 결과를 한 리스트에 이어 붙이면(extend) 순서도 그대로 유지돼요.
#   - 공부가 아니라 실사용이면 CHUNK_SIZE를 300~500으로 늘리는 것도 방법이에요. 청크 수 자체가 줄어요.
#   - 5단계(저장)를 만들면, 한 번 임베딩한 청크는 다시 보낼 필요가 없어져요. 사용량 문제 대부분이 거기서 해결돼요.
def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = []
    # BATCH_SIZE(20)개씩 나눠서 보낸다. 0, 20, 40, ... 위치에서 20개씩 자름
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        result = gemini_post(
            f"{EMBEDDING_MODEL}:batchEmbedContents",
            {
                "requests": [
                    {
                        "model": EMBEDDING_MODEL,
                        "content": {"parts": [{"text": text}]},
                        "outputDimensionality": EMBEDDING_DIMENSION,
                    }
                    for text in batch
                ]
            },
        )
        # 보낸 순서 그대로 돌아오니까, 이어 붙이기만 하면 texts와 순서가 맞아요
        vectors.extend(embedding["values"] for embedding in result["embeddings"])
    # 429가 나면 gemini_post가 HTTPException(429)을 던져요. 여기서 기다렸다 다시 보내지 않는 이유:
    #   이 함수는 질문 요청 중에도 불려요. 사용자가 1분씩 기다리게 하는 것보다 바로 알려 주는 게 나아서,
    #   기다렸다 다시 하는 건 scripts/build_rag_index.py(미리 전부 임베딩해 두는 스크립트)에서 해요.
    return vectors


# ──────────────────────────────────────────────
# 4단계: 청크 → (청크, 벡터) 짝
# ──────────────────────────────────────────────
# 벡터만 있으면 "이 벡터가 어느 청크 거였지?"를 알 수 없어요.
# 검색에서 뽑힌 벡터로 post_id, title, 본문 조각을 꺼내야 하니까 청크와 벡터를 짝지어 두세요.
#
# [힌트 4-1] 청크들에서 글(chunk 필드)만 모아서 embed_texts에 넣으세요.
#
# [힌트 4-2] 돌려받은 벡터 리스트는 청크 리스트와 순서가 같아요.
#   두 리스트를 같은 순서로 짝지을 땐 zip()을 쓰면 돼요.
#
# [힌트 4-3] 반환 모양은 정해 두었어요: [(청크, 벡터), (청크, 벡터), ...]
#   다른 모양이 더 편하면 바꿔도 돼요 (예: 청크에 벡터 필드를 추가하기).
def embedding_input(chunk: RagChunk) -> str:
    # chunk.py 힌트 3-3에서 고민했던 것: 두 번째 조각부터는 "제목: ..." 줄이 없어요.
    #   "금요일 오후 2시, 3층 대강의실" 조각만 봐서는 무슨 발표인지 알 수 없으니까,
    #   임베딩할 때만 제목을 앞에 붙여 줘요. (청크에 저장하는 글 자체는 그대로 둬요)
    if chunk.chunk.startswith("제목:"):
        return chunk.chunk
    return f"제목: {chunk.title}\n{chunk.chunk}"


def embed_chunks(chunks: list[RagChunk]) -> list[tuple[RagChunk, list[float]]]:
    vectors = embed_texts([embedding_input(chunk) for chunk in chunks])
    return list(zip(chunks, vectors, strict=True))  # strict=True: 개수가 다르면 바로 에러


# [확인 방법]
#   2단계까지 끝나면 (서버 없이, 프로젝트 루트에서):
#       python -c "from app.rag.embedding.embedding import embed_text; v = embed_text('안녕'); print(len(v), v[:3])"
#   768과 숫자 세 개가 나오면 성공이에요.
#
#   그다음 "뜻이 비슷하면 숫자도 비슷하다"를 직접 확인해 보세요.
#   Gemini가 돌려주는 벡터는 길이가 이미 1로 맞춰져 있어서(직접 재 봤어요),
#   두 벡터의 내적 sum(a * b for a, b in zip(v1, v2))이 곧 코사인 유사도예요.
#       v1 = embed_text("최종 발표는 어디서 해?")
#       v2 = embed_text("금요일 오후 2시, 3층 대강의실에서 발표합니다")
#       v3 = embed_text("BFS에서 방문 표시는 언제 하나요?")
#   v1·v2가 v1·v3보다 커야 해요. 이게 4단계 검색의 원리 전부예요.
#
#   주의: 호출할 때마다 Gemini 사용량이 쌓여요. 확인할 때 반복문으로 수백 번 부르지 마세요.
