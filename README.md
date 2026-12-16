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

| 화면 | 주소 | 할 수 있는 일 |
| --- | --- | --- |
| 게시판 | [`/`](http://127.0.0.1:8000/) | 글 목록·태그 필터·검색, 글과 댓글 보기, 글쓰기. 글쓰기 창의 **AI로 점검**이 중복 여부·작성 제안·제목·태그를 돌려줌 |
| AI 도우미 | [`/assistant`](http://127.0.0.1:8000/assistant) | 질문을 입력하면 RAG로 답변과 **참고 게시글**을 함께 보여 줌. 근거가 없으면 답하지 않음 |
| AI 에이전트 | [`/agent`](http://127.0.0.1:8000/agent) | 자유 요청(글 찾기, 댓글 정리, 논쟁 중인 글 찾기 등)을 처리하고 **실행 과정**에 사용한 도구와 인자를 표시 |

아래에서는 게시판 화면의 글쓰기 흐름 하나를 따라가며 세 기능이 어떻게 연결되는지 설명합니다.

## 질문 하나를 끝까지 따라갑니다

Chrome 통합 테스트에서 실제로 입력한 초안 하나가 **Agent → MCP 도구 → RAG 검색**을 거쳐 저장되기까지의 과정입니다. 각 단계에서 네 명의 구현 중 무엇을 골랐는지도 함께 설명합니다.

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

## ① 초안 입력 · 네 구현 중 무엇을 기반으로 삼았나

![글쓰기 창에 초안을 입력한 화면](docs/review-ui/01-draft.png)

네 명이 같은 게시판을 각자 구현했습니다. **글쓰기와 AI 점검이 연결된 웹 앱**을 기반으로 정하고, 다른 세 구현에서 검색과 도구 처리 방식을 가져왔습니다.

| 비교한 선택지 | 채택한 방식 | 이유 |
| --- | --- | --- |
| Flask · FastAPI | FastAPI + Pydantic | 작성 폼과 검토 결과의 입력·응답 형식을 유지 |
| SQLite · PostgreSQL | PostgreSQL + SQLAlchemy | 게시글 관계와 768차원 임베딩을 한 DB에 저장 |
| BAZE · Gemini | Gemini | 임베딩, 답변 생성, 도구 선택을 기존 코드로 연결 |

<details>
<summary>브랜치별로 가져온 설계 보기</summary>

| 브랜치 | 채택한 설계 | 적용 위치 |
| --- | --- | --- |
| `minseo/develop` | HTML·CSS·JavaScript 화면, FastAPI, Gemini Agent | [게시판과 API](app/main.py) |
| `kmh/develop` | 도구 입력 검증, 게시글별 근거 수 제한 | [Registry](app/tools/registry.py) · [검색](app/rag/search.py) |
| `kmj/develop` | 문장 경계 분할, 답변 가능 여부와 출처 검증 | [청킹](app/rag/chunk.py) · [답변 검증](app/services/rag_service.py) |
| `seo-dongyeon/develop` | 본문·댓글 분리, 원문 검색 실패 시 활용할 질문 확장 | [청킹](app/rag/chunk.py) · [질문 재작성](app/rag/rewrite.py) |

</details>

**환경 검증** · Python 3.12와 PostgreSQL 16에서 글 36개와 댓글 48개를 생성했습니다. 시드를 다시 실행했을 때 추가된 글은 0개였고, 새 글과 댓글의 저장·재조회도 확인했습니다.

<a id="step2"></a>

## ② ‘AI로 점검’ · Agent가 도구를 고릅니다

**AI로 점검**을 누르면 `POST /api/agent/review`가 [Agent](app/agent/agent.py)를 실행합니다. Agent는 요청 유형에 허용된 도구 목록을 Gemini에 넘기고, Gemini가 고른 도구를 실행한 뒤 결과를 다시 Gemini에 돌려줍니다. 이 과정을 필요한 정보가 모일 때까지 반복합니다.

```mermaid
flowchart LR
    A[요청 분류] --> B[허용 도구 목록 선택]
    B --> C[Gemini Function Calling]
    C -->|도구 호출| D[Registry 실행]
    D -->|결과 전달| C
    C -->|더 부를 도구 없음| E[답변·제안 생성]
```

이번 초안에서 실제로 기록된 단계입니다.

| 라운드 | Gemini가 고른 도구 | 인자 | 목적 |
| ---: | --- | --- | --- |
| 1 | `detect_duplicate` | 제목·본문 | 거의 같은 글이 있는지 (유사도 0.8 이상) |
| 1 | `search_posts` | `"프로세스 스레드 문맥 교환"` | 관련 글 검색 |
| 2 | `get_post_comments` | `post_id: 3` | 1라운드에서 찾은 #3의 본문과 댓글 확인 |
| 2 | `suggest_tags` | 제목·본문 | 비슷한 글의 태그 빈도 |

2라운드의 `post_id: 3`은 Gemini가 지어낸 번호가 아니라 1라운드 검색 결과에서 나온 번호입니다. 같은 도구와 인자는 반복하지 않으며, **도구당 최대 3회, 전체 최대 5라운드**로 제한합니다.

<a id="step3"></a>

## ③ 도구 호출 · 웹 Agent와 MCP가 같은 도구를 씁니다

기존에는 도구를 추가할 때 MCP 함수, Gemini용 JSON 명세, 실행 함수 목록을 따로 수정했습니다. 이제 [Tool Registry](app/tools/registry.py)에 **함수와 입력 모델을 한 번 등록**하면 두 경로가 같은 규칙으로 실행합니다.

```mermaid
flowchart LR
    A[웹 Agent] -->|Python 직접 호출| R[Tool Registry]
    B[외부 MCP 클라이언트] --> C[MCP 서버] --> R
    R --> D[입력 검증] --> E[도구 실행] --> F[JSON 결과와 로그]
```

웹 Agent는 같은 프로세스에서 Registry의 `list_tools()`와 `call_tool()`을 직접 호출합니다. MCP 서버는 외부 앱을 연결할 때만 실행합니다.

| 실제 문제 | 변경 전 | 변경 후 |
| --- | --- | --- |
| 12번 글의 댓글에 `[#999]`가 있다면? | 문자열에서 12와 999를 모두 추출 | 조회 결과의 `posts[].id`에서 **12만 기록** |
| 글 번호에 `true`가 들어온다면? | 호출 경로마다 검증이 다름 | DB 접근 전에 `INVALID_INPUT` 반환 |

**검증** · 실제 MCP HTTP 호출 6개 사례에서 웹 Agent와 같은 성공·오류 결과를 확인했습니다.

### MCP tool 목록

| 도구 | 입력 | 역할 |
| --- | --- | --- |
| `search_posts` | `query` | 질문과 관련된 글 검색 (원문 실패 시 재작성 1회) |
| `detect_duplicate` | `title, body` | 초안과 유사도 0.8 이상인 글을 중복 후보로 제시 |
| `get_post_comments` | `post_id` | 후보 글의 본문과 댓글 조회 |
| `suggest_tags` | `title, body` | 유사도 0.6 이상인 글의 태그를 빈도순으로 추천 |
| `get_active_posts` | `days`(기본 7), `limit`(기본 3) | 최근 댓글이 많이 달린 글과 최신 댓글 조회 |

외부 MCP 클라이언트는 `python -m app.mcp_server` 실행 후 `http://127.0.0.1:8001/mcp`로 연결합니다.

<a id="step4"></a>

## ④ `search_posts` 안쪽 · RAG 검색

`search_posts`, `detect_duplicate`, `suggest_tags`는 모두 같은 RAG 검색을 사용합니다. 이 단계에서 정한 것은 두 가지입니다. **글을 어떻게 자를지**, 그리고 **못 찾았을 때 질문을 다시 쓸지**입니다.

### RAG 구현 방식

```mermaid
flowchart LR
    subgraph IDX["색인 · build_rag_index"]
        P[게시글 + 댓글] --> D[문서 변환] --> C[청킹] --> E[Gemini 임베딩 768차원] --> DB[(chunk_embeddings)]
    end
    subgraph ASK["질문할 때"]
        Q[질문] --> QE[질문 임베딩] --> S[내적으로 유사도 계산] --> K[0.55 이상 · 글당 제한 · 상위 5개]
    end
    DB --> S
    K --> G[답변 생성 · 출처 검증]
```

| 단계 | 파일 | 하는 일 |
| --- | --- | --- |
| 문서 변환 | [document.py](app/rag/document.py) | 게시글의 제목·태그·본문·댓글을 검색용 텍스트로 정리 |
| 청킹 | [chunk.py](app/rag/chunk.py) | 본문과 댓글을 나누고 최대 500자, 겹침 100자로 분할 |
| 임베딩·저장 | [embedding.py](app/rag/embedding/embedding.py) · [store.py](app/rag/store.py) | 청크를 768차원으로 임베딩해 DB에 저장. 텍스트·모델 해시로 바뀐 청크만 다시 임베딩 |
| 검색 | [search.py](app/rag/search.py) · [rewrite.py](app/rag/rewrite.py) | 질문 벡터와 내적, 0.55 미만 제외, 글당 근거 수 제한. 결과가 없으면 질문 재작성 1회 |
| 답변 | [generate.py](app/rag/generate.py) · [rag_service.py](app/services/rag_service.py) | 근거만으로 답변 생성. `answerable`이 거짓이거나 출처가 검색 결과에 없으면 답하지 않음 |

### 질문은 본문에, 답은 댓글에 있었습니다

| 기존 문제 | 변경한 방식 |
| --- | --- |
| 100자씩 자르자 답변이 중간에서 끊김 | 본문과 댓글을 분리하고 제목·태그를 반복. 긴 글은 최대 500자, 겹침 100자로 분할 |
| 긴 글 하나가 상위 5개를 독점할 수 있음 | 답변 근거는 글당 최대 2개, 게시글 검색 도구는 글당 1개 선택 |
| 관련 글에도 답이 없을 수 있음 | 모델의 `answerable`과 실제 검색된 출처 ID를 함께 검증 |

<a id="eval"></a>

### 테스트 질문 5개와 결과

시드 36개 글에서 댓글에 답이 있는 질문 5개를 골랐습니다. 같은 글의 정답 구절이 상위 5개 조각 중 하나에 있으면 적중으로 셌습니다.

| 비교 단계 | 전체 조각 | 적중 | 평균 글 수 | 평균 근거 길이 |
| --- | ---: | ---: | ---: | ---: |
| 기존 100자·겹침 20자 | 182 | 5/5 | 2.4 | 563자 |
| 본문·댓글 분리, 500자·겹침 100자 | 91 | 5/5 | 3.2 | 938자 |
| 글당 최대 2개 적용 | 91 | 5/5 | 3.4 | 887자 |

`python -m scripts.eval_rag`로 재현합니다. 문자 두 개씩의 출현 빈도로 코사인 유사도를 계산한 오프라인 비교입니다. Gemini 임베딩, 질문 재작성, 답변 정확도는 측정하지 않았습니다.

| 테스트 질문 | 정답 근거 | 기존 순위 → 변경 후 순위 |
| --- | --- | ---: |
| BFS 방문 표시는 큐에 언제 해야 하나요? | 큐에 넣는 순간 방문 표시 | 2 → 2 |
| 프로세스와 스레드의 스택과 힙은 어떻게 공유하나요? | 스택은 개별 사용, 힙은 같은 프로세스에서 공유 | 2 → 2 |
| 브라우저에서 DNS 질의는 항상 발생하나요? | 유효한 캐시가 있으면 질의 감소 | 2 → 2 |
| TCP에서 send와 recv 호출 단위가 다른 이유는? | TCP는 바이트 스트림 | 1 → 1 |
| 발표 자료 링크를 공유하려면 권한은 어떻게 설정하나요? | 링크가 있는 모든 사용자에게 보기 허용 | 1 → 3 |

### 원문 검색이 실패할 때만 질문을 다시 씁니다

`search_posts`는 먼저 질문 그대로 검색합니다. 유사도 0.55 이상인 글이 있으면 그대로 끝나고, 없을 때만 Gemini로 질문을 한 번 바꿔 다시 검색합니다.

```mermaid
flowchart LR
    A[원문 검색] --> B{유사도 0.55 이상?}
    B -->|있음| C[결과 반환]
    B -->|없음| D[질문 재작성 1회]
    D --> E{재검색 결과}
    E -->|있음| C
    E -->|없음| F[근거 부족 안내]
```

‘레이지로드’와 ‘lazy loading’은 같은 뜻이지만 원문 검색으로는 찾지 못했습니다. Gemini로 원문 검색, 항상 재작성, 실패 시 재작성을 비교했습니다. **기술 용어를 확장하면 놓친 글을 찾을 수 있지만, 이미 답이 있는 질문까지 기다리게 됩니다.**

![Gemini 검색 시간 중앙값. TCP 질문은 항상 재작성 시 8.94초에서 조건부 재작성 시 0.70초로 줄었고, 나머지 두 질문은 더 오래 걸렸습니다.](docs/rag-search-time.svg)

| 질문 | 원문만 | 항상 재작성 | 실패 시 재작성 |
| --- | ---: | ---: | ---: |
| TCP 연결은 왜 세 번 확인해? | 3/3 | 3/3 | **3/3** |
| 레이지로드가 뭐야? | 0/3 | 2/3 | **2/3** |
| 점심 메뉴 추천해줘 | 전부 보류 | 전부 보류 | 전부 보류 |
| **재작성 시도** | 0회 | 9회 | **6회** |

위 표는 정답 구절을 검색한 횟수입니다. 레이지로드는 두 재작성 방식 모두 2번 찾았지만, 유효한 출처와 함께 답변한 횟수는 각각 **1번**이었습니다.

**결정** · [조건부 재작성](app/rag/rewrite.py)을 채택했습니다. 정답이 있는 두 질문에서 근거를 찾은 횟수는 항상 재작성할 때와 같은 **6회 중 5회**였습니다. 원문 검색이 실패하면 두 번 순차 검색하므로 더 오래 걸릴 수 있습니다.

<details>
<summary>Gemini 실험 조건과 응답 시간 보기 · 3개 질문 × 3가지 방식 × 3회</summary>

기본 시드에 [평가용 글 2개](scripts/eval_rag_examples.json)를 더한 38개 글, 96개 청크로 실행했습니다. `gemini-embedding-2`와 `gemini-3.5-flash-lite`를 사용하고 조건 순서를 바꿔 가며 측정했습니다.

| 방식 | 검색 시간 중앙값 | 최종 응답 시간 중앙값 | 재작성 시도 → 확장문 확보 |
| --- | ---: | ---: | ---: |
| 원문만 | 0.71초 | 0.80초 | 0 → 0 |
| 항상 재작성 | 7.41초 | 10.79초 | 9 → 7 |
| 실패 시 재작성 | 7.02초 | 8.78초 | 6 → 4 |

검색 시간은 질문 처리부터 후보 선별까지입니다. 최종 응답 시간에는 답변 생성도 포함하며, 후보가 없으면 생성을 생략합니다. 색인 구축과 별도 재시도 대기는 제외했습니다. 한 요청은 최종 응답까지 64.24초가 걸렸습니다.

레이지로드는 재작성 프롬프트에 예시로 들어 있습니다. 표본도 작아 다른 용어에서 같은 효과가 날지는 추가 검증이 필요합니다.

</details>

<a id="step5"></a>

## ⑤ 결과 확인과 저장 · 결정은 작성자가 합니다

![AI 점검 결과 화면](docs/review-ui/02-review.png)

| Chrome에서 확인한 항목 | 실제 Gemini 점검 결과 · 1회 15.1초 |
| --- | --- |
| 관련 글 | #3 프로세스와 스레드는 어떤 메모리를 공유하나요? |
| 중복 가능성 | **낮음** · 기존 글은 메모리 공유, 초안은 문맥 교환 비용을 질문 |
| 작성 제안 | **새 글 작성** |
| 선택한 제목 | 프로세스와 스레드의 문맥 교환 비용은 왜 차이가 나나요? |
| 추천 태그 | `#운영체제` `#스레드` |
| 사용 도구 | `detect_duplicate` → `search_posts` → `get_post_comments(3)` → `suggest_tags` |

AI는 제안만 합니다. 작성자가 제목과 태그를 적용하고 관련 글 링크를 열어 확인한 뒤 **저장을 눌렀을 때만** 글이 36개에서 37개로 늘었습니다. 새로고침 후에도 원문과 선택한 제목·태그가 유지됐습니다.

| 제목·태그 적용 | 저장 후 다시 열기 |
| --- | --- |
| ![제목과 태그를 적용한 화면](docs/review-ui/03-applied.png) | ![저장 후 다시 연 글](docs/review-ui/04-saved.png) |

<details>
<summary>Chrome 통합 테스트 다시 실행하기</summary>

[실행 방법](#guide)에 따라 별도 테스트 DB에 기본 데이터와 색인을 준비하고 앱을 실행합니다. Node.js와 Chrome이 필요합니다. 테스트는 Gemini API를 사용하고 **글 한 건을 실제로 저장**합니다. 반복 실행 시 기존 글에 따라 추천이 달라질 수 있습니다.

```bash
npm install --no-save --package-lock=false --prefix .venv/ui playwright-core
NODE_PATH="$PWD/.venv/ui/node_modules" TEST_BOARD_URL=http://127.0.0.1:8000 node tests/review-ui.cjs
```

[테스트 코드](tests/review-ui.cjs)는 실행 화면과 응답을 `logs/review-ui/`에 남깁니다.

</details>

<a id="lessons"></a>

## 구현하며 배운 점

- **자르는 크기보다 자르는 경계가 중요했습니다.** 질문은 본문에, 답은 댓글에 있는 경우가 많았습니다. 100자 단위로 자르면 답이 중간에서 끊겼고, 본문과 댓글을 나누자 조각 수는 절반(182 → 91)이 되면서도 적중은 유지됐습니다.
- **재작성은 정확도와 시간을 바꾸는 선택이었습니다.** 항상 재작성하면 이미 찾을 수 있는 질문까지 0.8초에서 8.9초로 느려졌습니다. 원문 검색이 실패할 때만 재작성하도록 바꿨습니다.
- **도구 정의는 한 곳에 있어야 했습니다.** MCP와 웹 Agent가 도구 명세를 따로 가지고 있을 때는 입력 검증이 경로마다 달랐습니다. Registry로 합친 뒤 6개 사례에서 두 경로의 결과가 같아졌습니다.
- **모델이 말한 값보다 도구가 돌려준 값을 믿어야 했습니다.** 글 번호와 출처는 모델의 답변 문자열이 아니라 도구 결과의 ID에서만 가져오도록 해 `[#999]` 같은 잘못된 번호가 기록되지 않게 했습니다.

<a id="limits"></a>

## 한계점과 개선 아이디어

| 한계 | 지금 상태 | 개선 아이디어 |
| --- | --- | --- |
| 새 글이 바로 검색되지 않음 | 저장 시 임베딩하지 않아 `python -m scripts.build_rag_index`를 다시 실행해야 함 | 저장 응답 후 `BackgroundTasks`로 해당 글만 색인 |
| 검색이 전체 순회 | 매 검색마다 모든 청크 벡터를 DB에서 읽어 Python에서 내적 계산 | 글이 늘면 pgvector 인덱스로 DB에서 근사 검색 |
| 응답이 느림 | AI 점검 1회 15.1초, 재작성이 겹친 요청은 최대 64.24초 | 단계별 진행 상황 스트리밍, 재작성 결과 캐시 |
| 평가 규모가 작음 | 오프라인 5문항, Gemini 3문항 × 3회. ‘레이지로드’는 재작성 프롬프트의 예시이기도 함 | 프롬프트에 없는 약어와 무관한 질문을 늘려 재작성 효과와 추가 시간을 비교 |
| 검색과 답변을 함께 평가 | 글을 찾고도 답하지 못한 경우의 원인을 나누지 않음 | 검색 적중, 모델의 `answerable`, 출처 검증 결과를 따로 기록 |
| 글 상세의 AI 요약 | 화면에 버튼은 있지만 서버에 `/api/posts/{id}/summary` 경로가 없음 | Agent의 `get_post_comments`를 쓰는 요약 API 추가 |
| 사용자 구분 없음 | 작성자 이름을 자유 입력 | 로그인과 작성자 권한 확인 |

<a id="guide"></a>

## 실행 방법과 환경 변수

Python 3.12와 Docker Compose로 프로젝트 루트에서 실행합니다. 기존 `.env`가 있다면 시드를 넣기 전에 대상 DB를 확인하세요.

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

```bash
docker compose up -d --wait db
python -m scripts.seed_posts
python -m uvicorn app.main:app --reload
```

빈 DB 기준 게시글 36개와 댓글 48개가 추가됩니다. AI 시연 전 별도 터미널에서 색인을 만듭니다. 이전 청킹 방식의 색인도 이 명령으로 갱신하세요. Gemini에 게시글과 질문이 전송되며 API 사용량이 발생합니다.

```bash
source .venv/bin/activate
python -m scripts.build_rag_index

# 외부 MCP 클라이언트를 연결할 때만 실행
python -m app.mcp_server
```

MCP 주소는 `http://127.0.0.1:8001/mcp`입니다. 서버는 Ctrl+C로, DB는 `docker compose down`으로 종료합니다.

<a id="api"></a>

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

## 데이터 구조

```mermaid
erDiagram
    posts ||--o{ comments : "댓글"
    posts ||--o{ post_tags : "태그 연결"
    tags ||--o{ post_tags : "태그 연결"
    posts ||--o{ chunk_embeddings : "검색 조각과 벡터"
```

[테이블 정의](app/models/models.py)에서 게시글·댓글·태그와 검색 청크의 관계를 확인할 수 있습니다. 청크는 게시글 ID와 순번으로 구분하고, 텍스트·모델·차원 해시로 변경을 감지합니다.

<details>
<summary>자동화 테스트 20개와 검색 실험 재현하기</summary>

```bash
# 자동화 테스트와 오프라인 청킹 실험
python -m unittest discover -s tests
python -m scripts.eval_rag

# Gemini 실측 27건 · API 사용량 발생
python -m scripts.benchmark_rewrite
```

[비교 스크립트](scripts/benchmark_rewrite.py)는 실행별 결과를 `logs/rewrite-benchmark/comparison-*/results.json`에 기록합니다.

</details>
