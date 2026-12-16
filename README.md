# forum-qa

크래프톤 정글 SW-AI Lab 16주차 과제 **AI 응용 게시판 도우미**.
스터디 Q&A 게시판(Sundown Q&A) 위에 RAG·MCP·Agent 기능을 단계별로 얹었다.

## 진행 상황

| 단계 | 내용 | 상태 |
| --- | --- | --- |
| Day 1 | 게시판 기본(목록·상세·작성·댓글, seed 글) | ✅ |
| Day 2 | LLM(Gemini) 연결, 임베딩·색인 | ✅ |
| Day 3 | RAG 질의응답 | ✅ |
| Day 4 | MCP 서버(tool 4개) | ✅ |
| Day 5 | Agent(통합 AI 도우미) + 글쓰기 "AI로 점검" | ✅ |

## 사용 기술

- 백엔드: Python, Flask, SQLite
- 프론트: Jinja 템플릿 + HTML/CSS/JS(fetch)
- LLM: Google Gemini (`google-genai` SDK)
  - 생성 `gemini-3.5-flash-lite`, 임베딩 `gemini-embedding-001`(768차원)
- 벡터 검색: 별도 벡터 DB 없이 SQLite에 벡터를 JSON으로 저장하고 numpy로 코사인 유사도 계산
- MCP: 공식 Python SDK `mcp` 2.x (`MCPServer`, `Client`)
- 테스트: pytest (Gemini는 가짜 객체로 바꿔서 실행, 142개)

## 실행

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   /  macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py            # http://127.0.0.1:5000
```

처음 실행하면 `forum.db`가 없으므로 스키마를 만들고 seed 글을 자동으로 넣는다.
DB를 처음 상태로 되돌리려면 `python seed.py` (직접 쓴 글도 지워짐).
직접 쓴 글을 남기고 새 seed 글만 추가하려면 `python seed.py --add`.

임베딩 색인은 AI 기능을 처음 쓸 때 자동으로 만든다. 미리 만들려면 `python rag.py`.
무료 티어는 임베딩을 분당 100개까지만 받아서 50개씩 나눠 보내고, 한도에 걸려 멈추면 다음 실행 때 남은 글부터 이어서 한다.

테스트: `python -m pytest -q`

### 환경 변수 (`.env`)

| 이름 | 필수 | 설명 |
| --- | --- | --- |
| `GEMINI_API_KEY` | O | Google AI Studio API 키 |
| `GEMINI_MODEL` | | 생성 모델 교체 (기본 `gemini-3.5-flash-lite`) |
| `GEMINI_EMBED_MODEL` | | 임베딩 모델 교체 (기본 `gemini-embedding-001`) |
| `FORUM_DB` | | MCP 서버를 따로 띄울 때 쓸 DB 경로 (기본 `forum.db`) |

키가 없어도 게시판 기본 기능은 동작하고, AI 기능만 오류 메시지를 보여 준다.

## 웹 화면

| 화면 | 경로 | 내용 |
| --- | --- | --- |
| 목록 | `/` | 제목·작성자·태그·작성일·답변 상태. 제목·본문 검색, 태그 필터, 답변대기만 보기, 10개씩 페이지. 공지 태그 글은 맨 위 고정 |
| 상세 | `/posts/<id>` | 본문·댓글·댓글 작성. **AI 요약** 버튼(질문/답변/남은 문제 세 줄) |
| 작성 | `/write` | 제목·본문·태그(최대 3개). 제목·본문 입력 중 **비슷한 글** 목록 표시, **AI로 점검** 버튼 |
| AI 도우미 | `/assistant` | 자유 입력 → Agent가 요청 유형을 분류해 처리. 답변, 참고한 글, 처리 단계(유형·사용 tool) 표시 |

사이드바의 **게시판 라디오**는 채널 3개를 넘겨 가며 보여 준다.
88.1 답변대기(댓글 없는 질문), 91.5 새 답변(최근 댓글), 95.7 AI 브리핑(이미 만들어 둔 AI 요약의 답변 줄. 라디오를 그릴 때 LLM은 부르지 않는다).

## API

| 메서드 | 경로 | 설명 |
| --- | --- | --- |
| GET | `/api/posts?tag=&q=&status=open&page=` | 글 목록(최신순, 10개씩) |
| GET | `/api/posts/<id>` | 글 상세 + 댓글 |
| POST | `/api/posts` | 글 작성 `{title, body, author, tags}` |
| POST | `/api/posts/<id>/comments` | 댓글 작성 `{author, body}` |
| POST | `/api/posts/<id>/summary` | AI 요약 (글이 안 바뀌었으면 저장된 요약) |
| POST | `/api/posts/similar` | 비슷한 글 `{title, body}` |
| POST | `/api/rag/ask` | RAG 질의응답 `{question, k}` |
| POST | `/api/agent/run` | Agent 실행. AI 도우미 `{message}` / AI로 점검 `{mode: "check", title, body, tags}` |
| GET | `/api/agent/runs?limit=` | 최근 Agent 실행 로그 |

잘못된 입력은 `400 {"error": "..."}`, 없는 글은 `404`, Gemini 한도 초과는 `429`, 그 밖의 Gemini 오류는 `503`.
로그인은 없고 닉네임만 받는다.

## 데이터 구조

```
posts        (id, title, body, author, created_at)
post_tags    (post_id, tag)                      글 1 : 태그 N, 소문자·최대 3개
comments     (id, post_id, author, body, created_at)
rag_chunks   (post_id, chunk_index, kind, doc_hash, title, text, embedding)   RAG 색인
summary_cache(post_id, doc_hash, summary)        AI 요약 캐시
mcp_logs     (tool, args, ok, error_code, error_msg, duration_ms, created_at)
agent_runs   (source, input, intent, status, answer, tools_used, steps, error, duration_ms, created_at)
```

- 답변완료/답변대기는 상태 컬럼 없이 댓글 유무로 계산한다.
- seed 글 102개(`seed_data.py`). 과제 질문(C·OS·PintOS·malloc·네트워크 등)과 생활·기숙사·진로 같은 비기술 글, 태그 86종.
  중복 탐지 시연용으로 같은 질문을 다르게 쓴 묶음이 있다(alarm-priority #3·#17·#29, realloc #6·#24, fork printf #9·#26, lazy load #12·#31).
- `doc_hash`는 제목·본문·태그·댓글로 만든 지문이다. 글이나 댓글이 바뀌면 값이 달라져서 색인과 요약을 다시 만든다.

## RAG 구현 방식

```
[색인] 글 → 구조 기반 청킹 → 임베딩(RETRIEVAL_DOCUMENT) → rag_chunks
[질문] 질문 → 검색어 재작성(LLM) → 원 질문·재작성 질의 둘 다 임베딩
      → 조각마다 코사인 유사도(두 점수 중 큰 값) → 상위 k개
      → 0.6 미만은 버림 → 남은 게 없으면 LLM 없이 "근거를 찾지 못했어"
      → 조각을 프롬프트에 붙여 답변 생성 → 답변 + 출처(글 번호·제목)
```

- **청킹**: 글자 수로 자르지 않고 글 구조대로 나눈다. 제목+태그+본문이 조각 1개, 댓글은 1개당 조각 1개(20자 미만 짧은 댓글은 옆 조각에 합침). 2000자를 넘는 조각만 다시 자른다.
  질문과 답이 한 벡터에 섞이지 않게 하려고 이렇게 했다.
- **쓰임별로 다른 조각 사용**: 질의응답·검색은 본문+댓글 조각 전부(답은 주로 댓글에 있음), 비슷한 글·태그 추천은 본문 조각만(새 글은 질문이라 기존 글의 질문 부분과 비교).
- **색인 갱신**: 질문이 올 때 `doc_hash`를 비교해 바뀐 글만 다시 임베딩한다.
- **검색어 재작성**: 짧은 한국어 질문에 영어 용어·동의어를 붙인 질의를 하나 더 만든다. 실패하면 원 질문만 쓴다.
- **근거 부족 처리**: 점수 문턱(0.6) 아래면 LLM을 부르지 않는다. 문턱을 넘어도 프롬프트에서 "자료에 없는 건 자료에 없다고 말하라"고 지시한다.
- **비슷한 글**(글쓰기 화면): 본문 조각 기준으로 유사도 0.65 이상이면서, 전체 글 중앙값보다 0.10 이상 높은 글만 보여 준다.
  "질문 있어요" 같은 일반 문장은 모든 글과 점수가 고르게 높게 나와서, 절대 점수만으로는 걸러지지 않았기 때문이다. 공지 글은 제외한다.

## MCP tool 목록

`mcp_server.py`. MCP SDK로 서버를 만들어 tool 4개를 노출한다. 전부 조회용이고 글을 쓰거나 지우는 tool은 없다.

| tool | 입력 | 하는 일 |
| --- | --- | --- |
| `search_posts` | `query`, `k`(1~10) | 벡터 검색 결과를 글 단위로 묶어 상위 k개. 글마다 점수·`relevant`(0.6 이상)·미리보기 |
| `get_post` | `post_id` | 글 본문·태그·댓글 전체 |
| `suggest_tags` | `text`, `max_tags` | 비슷한 기존 글(위 이웃 조건 통과)의 태그를 유사도로 가중 투표. 새 태그는 만들지 않음 |
| `summarize_thread` | `post_id` | 글+댓글을 질문/답변/남은 문제로 요약. 상세 화면 AI 요약과 같은 함수·캐시 |

- **입력 검증**: 빈 문자열, 길이 초과, 범위 밖 숫자, 없는 글 번호를 tool 함수 앞단에서 거른다.
- **오류 형식**: 모든 tool이 `{"ok": true, "data": ...}` 또는 `{"ok": false, "error": {"code", "message", "retryable"}}`.
  code는 `invalid_input`, `not_found`, `llm_rate_limit`, `llm_timeout` 등. SDK의 스키마 검사 오류도 같은 형식으로 바꾼다.
- **호출 로그**: 호출마다 `mcp_logs`에 tool·인자·성공 여부·오류 코드·소요 시간을 남긴다.
- **detect_duplicate를 만들지 않은 이유**: tool은 조회·실행만 하고 판단은 Agent(LLM)가 한다. 점수 문턱으로 중복을 단정하는 tool을 두면 "같은 주제, 다른 질문"을 가르지 못하고 판단 근거도 남지 않는다. 비슷한 글은 `search_posts`로 찾고 중복 여부는 Agent가 두 글을 읽고 정한다.

단독 실행: `python mcp_server.py` (stdio). `npx @modelcontextprotocol/inspector python mcp_server.py`로 tool을 직접 눌러 볼 수 있다.

## Agent 처리 흐름

`agent.py`. AI 도우미 화면과 글쓰기 "AI로 점검"이 같은 Agent를 쓴다.

```
입력 → 1) 요청 유형 분류(LLM 1회, JSON 스키마로 6개 중 하나)
     → 2) 유형에 맞는 tool만 모델에게 보여 줌
     → 3) 루프: 모델이 tool 호출 요청 → 안전장치 검사 → MCP Client로 실행 → 결과를 대화에 붙임 → 반복
            모델이 tool 없이 답하면 끝
     → 4) 답의 [#번호] 중 이번 실행에서 tool로 실제 본 글만 출처로 인정
     → 5) agent_runs에 유형·단계별 호출·답·소요 시간 저장
```

| 유형 | 쓸 수 있는 tool |
| --- | --- |
| search 글 찾기 | search_posts |
| qa 질문 답변 | search_posts, get_post |
| summarize 요약 | search_posts, summarize_thread |
| tags 태그 추천 | suggest_tags |
| check 글 점검 | search_posts, get_post, suggest_tags |
| unsupported | 없음 (LLM 추가 호출 없이 바로 거절) |

안전장치
- 첫 턴은 tool을 반드시 1번 부르게 강제하고, 이후는 모델이 고른다.
- 최대 5턴. 넘으면 tool을 끄고 지금까지 받은 결과로 답하게 한다.
- 같은 tool을 같은 인자로 다시 부르면 막는다(`repeated_call`). tool별 3회 초과도 막는다(`too_many_calls`). 유형 밖 tool은 `tool_not_allowed`.
- 막히거나 실패한 호출은 오류 메시지를 모델에게 돌려줘서 다음 행동에 반영하게 한다.

Agent는 MCP 서버에 같은 프로세스 안 `Client`로 붙는다. tool 이름·설명·입력 스키마를 서버의 `list_tools`에서 받아 Gemini에 넘기므로, tool 정의는 서버 한 곳에만 있다.

## 통합 시나리오: 글쓰기 "AI로 점검"

중복 시연 묶음(#3·#17·#29)과 같은 증상의 글을 작성 화면에서 점검했다. 2026-12-16, 실제 Gemini 호출 결과.

입력
- 제목: `alarm-priority 테스트가 계속 FAIL 나요`
- 본문: `PintOS alarm clock 구현했는데 alarm-priority만 실패합니다. 깨어나는 순서가 우선순위대로가 아니에요. 어디를 봐야 할까요?`
- 태그: `pintos`

결과 (17.3초)
- 사용 tool: `search_posts` → `get_post` → `suggest_tags`
- 판정: **비슷한 글 있음** (similar)
- 제안 제목: `PintOS alarm-priority 테스트 FAIL - 깨어나는 순서가 우선순위대로 안 될 때`
- 추천 태그: `pintos`, `thread`, `스케줄링`
- 참고 글
  - #3 PintOS alarm-priority 테스트만 계속 실패해요: thread_yield나 intr_yield_on_return()을 확인하라는 답변이 있음
  - #17 alarm-priority 테스트 FAIL, 우선순위 순서대로 안 깨어나요: 같은 증상을 다룸
- 조언: 기존 글에 해결책 댓글이 있으니 새로 올리기 전에 참고

#17은 증상까지 같은 글이라 duplicate가 기대값이었는데 similar로 나왔다. 아래 한계에 적었다.

## 테스트 질문 5개와 결과

AI 도우미 화면(`/api/agent/run`)에 입력한 결과. 2026-12-16, 실제 Gemini 호출.

| # | 질문 | 분류 | 사용 tool | 결과 |
| --- | --- | --- | --- | --- |
| 1 | realloc 성능 개선 관련 글 있어? | search | search_posts | #24, #6, #23 세 글을 한 줄 설명과 함께 나열 |
| 2 | fork 하고 나서 printf가 두 번 찍히는 이유가 뭐야? | qa | search_posts, get_post | stdout 버퍼가 fork 때 자식에게 복사돼 두 번 flush된다, fork 전에 `fflush(stdout)`이나 줄바꿈으로 해결. 출처 #9 |
| 3 | #12 글 요약해 줘 | summarize | summarize_thread | 질문: lazy loading 중 같은 주소 페이지 폴트 반복 / 답변: 프레임만 할당하고 `pml4_set_page`로 매핑을 안 해서 / 남은 문제: 없음 |
| 4 | Docker 볼륨 마운트했는데 파일이 안 보여요 라는 글에 어떤 태그를 달까? | tags | suggest_tags | `docker`, `환경설정` 추천. 근거 #39, #81, #54 |
| 5 | 내일 서울 날씨 알려줘 | unsupported | 없음 | 도우미가 할 수 있는 일(글 찾기·질문 답변·요약·태그 추천·글 점검)을 안내하고 거절 |

## 구현하며 배운 점

- MCP는 이 규모에선 필수가 아니다. tool 4개를 Agent가 같은 프로세스에서 부르는 구조라 함수를 직접 import해도 동작은 같다. tool 정의를 서버 한 곳에 두고, Claude Desktop 같은 외부 클라이언트가 붙을 수 있게 된다는 점에서 의미가 있다. 이번에는 MCP SDK로 서버를 만들어 tool을 노출한 것이고, 프로토콜 규격 자체를 구현한 것은 아니다.
- 중복 판단을 tool(점수 문턱)이 아니라 Agent(LLM)에게 맡겼다. tool은 조회만, 판단은 LLM이 하도록 역할을 나누니 tool 설계가 단순해졌다.
- 유사도 점수는 절대값만으로는 문턱을 정하기 어렵다. 일반적인 문장은 모든 글과 점수가 고르게 높아서, 전체 중앙값 대비 얼마나 높은지(lift)를 같이 봤다.
- 청킹은 글자 수보다 데이터 구조(본문/댓글)대로 나누는 게 쓰임에 맞게 골라 쓰기 좋았다.

## 한계점과 개선 아이디어

- **같은 글의 조각이 top-k를 나눠 가짐**: 본문·댓글 조각이 각각 검색되므로, 한 글의 조각 여러 개가 상위 k자리를 차지하면 다른 글이 밀린다. `search_posts`는 k×3개를 가져와 글 단위로 묶는 것으로 줄였지만 `/api/rag/ask`는 조각 단위 그대로다.
- **"추천해 줘" 말투 오탐**: "점심 메뉴 추천 좀"처럼 말투가 비슷한 글끼리 점수가 높게 나온다. 지금은 절대 점수 + lift 문턱으로 거른 것일 뿐이고, 문턱 근처 간격이 0.013밖에 안 돼서 글이 늘면 다시 재야 한다. 근본적으로는 리랭커(질문·후보를 같이 보고 다시 점수 매기는 모델)가 필요하다. 키워드 점수(BM25)를 섞는 것도 시도했지만 이 게시판에선 "추천"이 드문 단어라 오히려 오탐 점수를 올려서 넣지 않았다.
- **댓글 하나만 달려도 글 전체 재임베딩**: 색인 갱신 단위가 글이라, 댓글이 추가되면 그 글의 본문·댓글 조각을 전부 다시 임베딩한다. 조각 단위 지문으로 바꾸면 줄일 수 있다.
- **점검 판정이 LLM에 따라 흔들림**: 위 통합 시나리오처럼 증상까지 같은 글(#17)도 similar로 판정되는 경우가 있다. 판정 기준을 예시와 함께 프롬프트에 더 구체적으로 주거나, 판정 근거(같은 증상인지, 기존 답으로 해결되는지)를 항목별로 먼저 답하게 하는 방법이 있다.
- **무료 티어 한도**: Agent 실행 한 번에 Gemini 호출이 3~5회라 연속으로 쓰면 429가 난다. 자동 재시도는 하지 않고 바로 오류를 보여 준다.
- **로그인 없음**: 닉네임만 받으므로 글·댓글 수정·삭제 권한 관리가 없다.

## 구조

```
app.py          Flask 앱: 화면 라우트 + JSON API + 입력 검증
db.py           SQLite 접근 함수(list_posts, get_post, create_post, create_comment …)
schema.sql      게시판 테이블: posts, post_tags, comments
seed_data.py    seed 게시글 102개 (중복 탐지 시연용 유사 글 묶음 포함)
seed.py         DB 초기화 + seed 입력 (--add: 없는 seed 글만 추가)
llm.py          Gemini 호출(generate, embed, Agent용 chat_step). 실패는 LLMError 하나로
rag.py          청킹·색인·검색·질의응답·비슷한 글·태그 추천
summary.py      글+댓글 요약(캐시)
mcp_server.py   MCP 서버(tool 4개, 입력 검증, 오류 형식, 호출 로그)
agent.py        통합 AI 도우미 Agent(분류, tool 루프, 안전장치, 실행 로그)
radio.py        사이드바 라디오 채널 데이터
templates/      Jinja 템플릿 (base, list, detail, write, assistant, 사이드바·배지 조각)
static/         board.css(시안 스타일), api.js(fetch 공용), detail.js, write.js, assistant.js, radio.js
tests/          API·RAG·MCP·Agent 테스트 (pytest)
```
