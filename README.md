# Jungle AI 게시판

**정글 13기 4팀 · 16주차** · [① 초안](#step1)　/　[② Agent](#step2)　/　[③ MCP 도구](#step3)　/　[④ RAG 검색](#step4)　/　[⑤ 저장](#step5)　/　[실행 방법](#guide)

<a id="intro"></a>

> **“이 질문, 새 글로 올릴까요? 기존 글에 댓글로 물어볼까요?”**

게시판에서 비슷한 글을 찾고, 본문과 댓글에 이미 답이 있는지 확인합니다. AI가 근거와 함께 다음 행동을 제안하고 작성자가 직접 수정하고 저장합니다.

<details>
<summary>README 항목 찾기</summary>

| 항목 | 위치 | 항목 | 위치 |
| --- | --- | --- | --- |
| 프로젝트 소개 | [맨 위](#intro) | Agent 처리 흐름 | [② Agent](#step2) |
| 사용 기술 | [사용 기술](#stack) | MCP tool 목록 | [③ MCP 도구](#step3) |
| 웹 화면 설명 | [웹 화면](#screens) | RAG 구현 방식 | [④ RAG 검색](#step4) |
| 실행 방법과 환경 변수 | [실행 방법](#guide) | 테스트 질문 5개와 결과 | [테스트 질문](#eval) |
| API 목록 | [API 목록](#api) | 통합 시나리오 실행 결과 | [⑤ 저장](#step5) |
| 데이터 구조 | [데이터 구조](#data) | 구현하며 배운 점 | [배운 점](#lessons) |
| | | 한계점과 개선 아이디어 | [한계점](#limits) |

</details>

<a id="stack"></a>

## 사용 기술

| 영역 | 기술 | 쓰는 곳 |
| --- | --- | --- |
| 서버 | Python 3.12 · FastAPI · Pydantic | API, 입력·응답 형식 검증 |
| DB | PostgreSQL 16 (Docker Compose) · SQLAlchemy · psycopg | 게시글·댓글·태그, 청크별 768차원 임베딩 (`ARRAY(Float)`) |
| AI | Gemini REST API · `gemini-embedding-2` · `gemini-3.5-flash-lite` | 임베딩, 질문 재작성, 답변 생성, Function Calling |
| 도구 | MCP Python SDK (Streamable HTTP) | 외부 클라이언트용 게시판 도구 5개 |
| 화면 | HTML · CSS · JavaScript | 게시판, RAG 질문, Agent 페이지 |
| 테스트 | unittest · Playwright (Chrome) | 단위 테스트 20개, 웹 통합 테스트 |

<a id="screens"></a>

## 웹 화면

| 화면 | 주소 | 캡쳐 |
| --- | --- | --- |
| 게시판 | [`/`](http://127.0.0.1:8000/) | <img width="942" height="463" alt="image" src="https://github.com/user-attachments/assets/ab53a204-be87-47b3-80d9-fe5550b33b78" />|
| AI 도우미 | [`/assistant`](http://127.0.0.1:8000/assistant) | <img width="451" height="328" alt="image" src="https://github.com/user-attachments/assets/96e75e3b-18ca-42cc-995b-0c8e70b9dfec" />|
| AI 에이전트 | [`/agent`](http://127.0.0.1:8000/agent) | <img width="522" height="406" alt="image" src="https://github.com/user-attachments/assets/0c7834c8-7162-42ac-8ff3-9af84049da12" />|

<br/>

## 통합 시나리오 : 초안 작성부터 AI 점검, 게시글 저장까지

Chrome 통합 테스트에서 실제로 입력한 초안 하나가 **Agent → MCP 도구 → RAG 검색**을 거쳐 저장되기까지의 과정

> 프로세스와 스레드 차이를 공부했는데 문맥 교환 비용이 아직 헷갈립니다.
> 이 질문을 게시판에 올려도 될까요?

```mermaid
flowchart LR
    U["① 초안 입력"] --> A["② Agent<br/>도구 선택"]
    A --> R["③ Tool Registry<br/>MCP와 공유"]
    R --> S["④ RAG 검색<br/>청킹 · 재작성"]
    S --> A
    A --> O["⑤ 제안 확인 · 저장"]
```

<a id="step1"></a>

## ① 초안 입력 

![글쓰기 창에 초안을 입력한 화면](docs/review-ui/01-draft.png)

<details>
<summary>브랜치별로 가져온 설계 보기</summary>

| 브랜치 | 채택한 설계 | 적용 위치 |
| --- | --- | --- |
| `minseo/develop` | HTML·CSS·JavaScript 화면, FastAPI, Gemini Agent | [게시판과 API](app/main.py) |
| `kmh/develop` | 도구 입력 검증, 게시글별 근거 수 제한 | [Registry](app/tools/registry.py) · [검색](app/rag/search.py) |
| `kmj/develop` | 문장 경계 분할, 답변 가능 여부와 출처 검증 | [청킹](app/rag/chunk.py) · [답변 검증](app/services/rag_service.py) |
| `seo-dongyeon/develop` | 본문·댓글 분리, 원문 검색 실패 시 활용할 질문 확장 | [청킹](app/rag/chunk.py) · [질문 재작성](app/rag/rewrite.py) |

</details>

<a id="step2"></a>

<br/><br/>

## ② ‘AI로 점검’ 

**AI로 점검**을 누르면 `POST /api/agent/review`가 [Agent](app/agent/agent.py)를 실행.
1. **유사 게시글 검색** · `detect_duplicate`, `search_posts`로 비슷한 글을 찾습니다. → 1라운드
2. **관련 게시글 상세 조회** · 찾은 글 #3의 본문과 댓글을 MCP 도구 `get_post_comments`로 가져오고, `suggest_tags`로 태그 후보를 모읍니다. → 2라운드
3. **제안** · 중복 가능성, 추천 제목, 추천 태그, 참고 게시글을 돌려줍니다. → 3라운드

<img width="623" height="425" alt="스크린샷 2026-12-17 오전 1 27 52" src="https://github.com/user-attachments/assets/664fd83c-4898-48f2-86f1-ee705bbd1f01" />

<br/>

| 라운드 | Gemini가 고른 도구 | 인자 | 목적 |
| ---: | --- | --- | --- |
| 1 | `detect_duplicate` | 제목·본문 | 거의 같은 글이 있는지 (유사도 0.8 이상) |
| 1 | `search_posts` | `"프로세스 스레드 문맥 교환"` | 관련 글 검색 |
| 2 | `get_post_comments` | `post_id: 3` | 1라운드에서 찾은 #3의 본문과 댓글 확인 |
| 2 | `suggest_tags` | 제목·본문 | 비슷한 글의 태그 빈도 |


<a id="step3"></a>

<br/><br/>

## ②-a. 도구 호출 · 웹 Agent와 MCP가 같은 도구를 씀

[Tool Registry](app/tools/registry.py)에 **함수와 입력 모델을 한 번 등록**하면 두 경로가 같은 규칙으로 실행
- **웹 Agent** : MCP 서버를 거치지 않고, 같은 프로세스 안에서 Registry 함수 `list_tools()`, `call_tool()`을 바로 호출
- **외부 MCP 클라이언트** : 외부 MCP 클라이언트는 `python -m app.mcp_server` 실행 후 `http://127.0.0.1:8001/mcp`로 연결

<img width="622" height="284" alt="image" src="https://github.com/user-attachments/assets/c7c543e7-c55c-4dd0-9a82-a310a635b644" />


### MCP tool 목록

| 도구 | 입력 | 역할 |
| --- | --- | --- |
| `search_posts` | `query` | 질문과 관련된 글 검색 (원문 실패 시 재작성 1회) |
| `detect_duplicate` | `title, body` | 초안과 유사도 0.8 이상인 글을 중복 후보로 제시 |
| `get_post_comments` | `post_id` | 후보 글의 본문과 댓글 조회 |
| `suggest_tags` | `title, body` | 유사도 0.6 이상인 글의 태그를 빈도순으로 추천 |
| `get_active_posts` | `days`(기본 7), `limit`(기본 3) | 최근 댓글이 많이 달린 글과 최신 댓글 조회 |


<a id="step4"></a>

<br/><br/>

## ②-b `search_posts` 안쪽 · RAG 검색

`search_posts`, `detect_duplicate`, `suggest_tags`는 모두 같은 RAG 검색을 사용 <br/>

a. 글을 어떻게 자를지 <br/>
b. 못 찾았을 때 질문을 다시 쓸지


### RAG 구현 방식
<img width="621" height="312" alt="image" src="https://github.com/user-attachments/assets/1b6c01a0-b6a6-4331-bdc0-77d8bc0d5571" />


| 단계 | 파일 | 하는 일 |
| --- | --- | --- |
| 문서 변환 | [document.py](app/rag/document.py) | 게시글의 제목·태그·본문·댓글을 검색용 텍스트로 정리 |
| 청킹 | [chunk.py](app/rag/chunk.py) | 본문과 댓글을 나누고 최대 500자, 겹침 100자로 분할 |
| 임베딩·저장 | [embedding.py](app/rag/embedding/embedding.py) · [store.py](app/rag/store.py) | 청크를 768차원으로 임베딩해 DB에 저장. 텍스트·모델 해시로 바뀐 청크만 다시 임베딩 |
| 검색 | [search.py](app/rag/search.py) · [rewrite.py](app/rag/rewrite.py) | 질문 벡터와 내적, 0.55 미만 제외, 글당 근거 수 제한. 결과가 없으면 질문 재작성 1회 |
| 답변 | [generate.py](app/rag/generate.py) · [rag_service.py](app/services/rag_service.py) | 근거만으로 답변 생성. `answerable`이 거짓이거나 출처가 검색 결과에 없으면 답하지 않음 |

---

### RAG 개선 사항

| 문제 | 바꾼 것 | 결과 |
| --- | --- | --- |
| 100자씩 자르자 댓글 속 답이 중간에서 끊김 | 본문·댓글을 따로 자르고, 조각마다 제목·태그를 붙여 500자(겹침 100자) 단위로 분할 | 조각 182 → 91개, 적중 5/5 유지 |
| 긴 글 하나가 상위 5개를 독점 | 답변 근거는 글당 최대 2개 | 근거로 쓰인 글 평균 3.2 → 3.4개 |
| 관련 글에 답이 없어도 그럴듯하게 답할 수 있음 | 모델의 `answerable`과 실제 검색된 출처 ID를 함께 검증 | 근거가 없으면 답하지 않음 (단위 테스트로 확인) |

<a id="eval"></a>

#### RAG의 검색(Retrieval) 단계를 개선

`search_posts`는 먼저 질문 그대로 검색. 유사도 0.55 이상인 글이 있으면 그대로 끝나고, 없을 때만 Gemini로 질문을 한 번 바꿔 다시 검색.
<img width="674" height="322" alt="image" src="https://github.com/user-attachments/assets/4aea5a17-356d-4ee7-8d6c-5e2ac2bf9a10" />

‘레이지로드’와 ‘lazy loading’은 같은 뜻이지만 원문 검색으로는 찾지 못했습니다. Gemini로 원문 검색, 항상 재작성, 실패 시 재작성을 비교했습니다. **기술 용어를 확장하면 놓친 글을 찾을 수 있지만, 이미 답이 있는 질문까지 기다리게 됩니다.**
위 표는 정답 구절을 검색한 횟수입니다. 레이지로드는 두 재작성 방식 모두 2번 찾았지만, 유효한 출처와 함께 답변한 횟수는 각각 **1번**이었습니다.

**결정** · [조건부 재작성](app/rag/rewrite.py)을 채택. 정답이 있는 두 질문에서 근거를 찾은 횟수는 항상 재작성할 때와 같은 **6회 중 5회**. 원문 검색이 실패하면 두 번 순차 검색하므로 더 오래 걸릴 수 있습니다.

<a id="step5"></a>

<br/><br/>

### ③ 결과 확인과 저장

AI는 제안만 하고, 반영과 저장은 작성자가 직접.

![AI 점검 결과 화면](docs/review-ui/02-review.png)

| 항목 | 실제 점검 결과 (Gemini 1회 · 15.1초) |
| --- | --- |
| 관련 글 | #3 프로세스와 스레드는 어떤 메모리를 공유하나요? |
| 중복 가능성 | **낮음** · 기존 글은 메모리 공유, 초안은 문맥 교환 비용을 질문 |
| 작성 제안 | **새 글 작성** |
| 추천 제목 | 프로세스와 스레드의 문맥 교환 비용은 왜 차이가 나나요? |
| 추천 태그 | `#운영체제` `#스레드` |
| 사용 도구 | `detect_duplicate` → `search_posts` → `get_post_comments(3)` → `suggest_tags` |

1. **제목·태그 적용** : 추천 제목과 태그를 작성 폼에 반영
2. **저장** : 게시하기를 눌렀을 때만 글 36개 → 37개
3. **다시 열기** : 새로고침 후에도 원문과 선택한 제목·태그 유지

| 제목·태그 적용 | 저장 후 다시 열기 |
| --- | --- |
| ![제목과 태그를 적용한 화면](docs/review-ui/03-applied.png) | ![저장 후 다시 연 글](docs/review-ui/04-saved.png) |

<details>
<summary>Chrome 통합 테스트 다시 실행하기</summary>

- [실행 방법](#guide)대로 별도 테스트 DB에 기본 데이터와 색인 준비 후 앱 실행
- Node.js와 Chrome 필요
- Gemini API를 사용하고 **글 한 건을 실제로 저장**. 반복 실행하면 기존 글에 따라 추천이 달라질 수 있음

```bash
npm install --no-save --package-lock=false --prefix .venv/ui playwright-core
NODE_PATH="$PWD/.venv/ui/node_modules" TEST_BOARD_URL=http://127.0.0.1:8000 node tests/review-ui.cjs
```

[테스트 코드](tests/review-ui.cjs)는 실행 화면과 응답을 `logs/review-ui/`에 저장.

</details>

<a id="lessons"></a>

<br/><br/>

## 구현하며 배운 점

| 주제 | 겪은 문제 | 바꾼 것 | 배운 점 |
| --- | --- | --- | --- |
| **청킹 기준** | 100자 단위로 자르자 댓글 속 답이 중간에서 끊김 | 본문·댓글 분리, 500자·겹침 100자 | 글자 수보다 **본문·댓글 경계**로 잘라야 함<br/>조각 182 → 91개, 적중 5/5 유지 |
| **질문 재작성 시점** | 항상 재작성하면 원문으로 찾는 질문도 0.8초 → 8.9초 | 원문 검색 실패 시에만 재작성 | 검색 정확도와 **응답 시간**을 함께 따져야 함 |
| **도구 정의 위치** | MCP와 웹 Agent가 도구 명세를 따로 가져 입력 검증이 경로마다 다름 | Tool Registry 하나로 통합 | 도구는 **한 곳에 정의**해야 호출 경로가 달라도 결과가 같음<br/>6개 사례에서 두 경로 결과 일치 |
| **글 번호 추출 기준** | 문자열에서 글 번호를 뽑자 12번 글 댓글 속 `[#999]`까지 기록 | 도구 결과의 `posts[].id`에서만 추출 | 텍스트에 적힌 값보다 **도구가 돌려준 ID**를 믿어야 함 |

<a id="limits"></a>

<br/><br/>

## 한계점과 개선 아이디어

| 한계 | 지금 상태 | 개선 아이디어 |
| --- | --- | --- |
| 새 글이 바로 검색되지 않음 | 저장 시 임베딩하지 않음. `python -m scripts.build_rag_index` 재실행 필요 | 저장 응답 후 `BackgroundTasks`로 해당 글만 색인 |
| 검색이 전체 순회 | 검색마다 모든 청크 벡터를 DB에서 읽어 Python에서 내적 | 글이 늘면 pgvector 인덱스로 DB에서 근사 검색 |
| 응답이 느림 | AI 점검 1회 15.1초, 재작성이 겹친 요청은 최대 64.24초 | 단계별 진행 상황 스트리밍, 재작성 결과 캐시 |
| 평가 규모가 작음 | 오프라인 5문항, Gemini 3문항 × 3회. ‘레이지로드’는 재작성 프롬프트의 예시이기도 함 | 프롬프트에 없는 약어와 무관한 질문을 늘려 재작성 효과와 추가 시간 비교 |
| 검색과 답변을 함께 평가 | 글을 찾고도 답하지 못한 경우의 원인을 나누지 않음 | 검색 적중, 모델의 `answerable`, 출처 검증 결과를 따로 기록 |
| 사용자 구분 없음 | 작성자 이름을 자유 입력 | 로그인과 작성자 권한 확인 |

<a id="guide"></a>

<br/><br/>

## 실행 방법과 환경 변수

Python 3.12 + Docker Compose, 프로젝트 루트에서 실행. 기존 `.env`가 있으면 시드 전에 대상 DB 확인.

**1. 설치**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

| 환경 변수 | 설정 |
| --- | --- |
| `DATABASE_URL` | Compose 사용 시 예시 값 유지 · 로컬 포트 55432 |
| `GEMINI_API_KEY` | AI 기능에 필요 · 게시판만 사용하면 빈 값 유지 |
| `RAG_QUERY_REWRITE` | 기본 `true` · 원문 검색 결과가 없을 때만 한 번 재작성. `false`이면 원문만 검색 |

**2. DB · 시드 · 서버 실행**

```bash
docker compose up -d --wait db
python -m scripts.seed_posts
python -m uvicorn app.main:app --reload
```

빈 DB 기준 게시글 36개, 댓글 48개 추가.

**3. RAG 색인 · MCP 서버** (별도 터미널)

```bash
source .venv/bin/activate
python -m scripts.build_rag_index

# 외부 MCP 클라이언트를 연결할 때만 실행
python -m app.mcp_server
```

- 색인은 AI 시연 전에 실행. 이전 청킹 방식의 색인도 이 명령으로 갱신
- Gemini에 게시글과 질문이 전송되며 API 사용량 발생
- MCP 주소 `http://127.0.0.1:8001/mcp` · 서버는 Ctrl+C, DB는 `docker compose down`으로 종료

<a id="api"></a>

<br/><br/>

## API 목록

| 메서드 | 경로 | 입력 | 응답 |
| --- | --- | --- | --- |
| GET | `/api/posts/list` | 없음 | 게시글 목록과 태그 |
| GET | `/api/posts/?id=3` | 게시글 ID | 본문, 태그, 댓글. 없는 글은 404 |
| POST | `/api/posts/` | `title, body, author, tags` | 저장된 글과 ID |
| POST | `/api/comments/?id=3` 또는 `/api/posts/comments?id=3` | 게시글 ID와 `author, body` | 저장된 댓글 |
| POST | `/api/rag/ask` | `question` | `answer, sources` |
| POST | `/api/agent/chat` | `message` | 답변, 요청 유형, 사용 도구, 단계, 반복 한도 도달 여부 |
| POST | `/api/agent/review` | `title, body, tags` | 중복 근거, 추천 행동, 제목·태그 |

[Swagger UI에서 실행하기](http://127.0.0.1:8000/docs)

<a id="data"></a>

<br/><br/>

## 데이터 구조

```mermaid
erDiagram
    posts ||--o{ comments : "댓글"
    posts ||--o{ post_tags : "태그 연결"
    tags ||--o{ post_tags : "태그 연결"
    posts ||--o{ chunk_embeddings : "검색 조각과 벡터"
```

- [테이블 정의](app/models/models.py) : 게시글·댓글·태그와 검색 청크의 관계
- 청크는 게시글 ID + 순번으로 구분, 텍스트·모델·차원 해시로 변경 감지

<details>
<summary>자동화 테스트 20개와 검색 실험 재현하기</summary>

```bash
# 자동화 테스트와 오프라인 청킹 실험
python -m unittest discover -s tests
python -m scripts.eval_rag

# Gemini 실측 27건 · API 사용량 발생
python -m scripts.benchmark_rewrite
```

[비교 스크립트](scripts/benchmark_rewrite.py)는 실행별 결과를 `logs/rewrite-benchmark/comparison-*/results.json`에 기록.

</details>
