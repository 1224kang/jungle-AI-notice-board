## Day 4 - 2026-12-14

### 오늘 목표

- 게시판 기능을 LLM이 호출할 수 있는 MCP tool 4개로 노출하기: `get_post`, `search_posts`, `detect_duplicate`, `suggest_tags`
- tool 입력값 검증, 오류 응답, 호출 로그(DB)를 공통 처리 한 곳(`call_tool`)에서 구현하기
- 테스트와 로컬 스크립트로 tool 요청과 응답을 확인하기 (MCP 클라이언트 연결은 선택)

### 오늘 구현한 것

중간에 탑다운으로 방향을 바꿨다. 로직은 Claude가 작성하고, 나는 MCP 연결과 흐름 이해에 집중했다. (`call_tool`은 원리만 확인)

| 파일 | 함수 | 하는 일 |
| --- | --- | --- |
| `services/tools.py` | `get_post_tool`, `search_posts_tool` | DB 조회 (`posts_repo`) |
| | `detect_duplicate_tool` | 초안 임베딩 → Day 3 `search` → high / possible / none |
| | `suggest_tags_tool`, `parse_tags` | 기존 태그 + 글 → LLM → 답 정리 |
| | `call_tool`, `log_tool_call` | 이름 확인 → 검증 → 실행 → 오류 코드 → 로그 |
| `mcp_server.py` | `on_list_tools`, `on_call_tool` | `list_tools` / `call_tool`을 MCP(stdio)로 노출 |
| `.mcp.json` (gitignore) | | VS Code Claude Code에 서버 등록 |

### 핵심 개념 정리

| 개념 | 한 줄 정의 | 이 프로젝트에서 쓰인 곳 |
| --- | --- | --- |
| MCP | LLM 앱(클라이언트)이 외부 도구·데이터를 표준 형식으로 찾고(`tools/list`) 부르는(`tools/call`) 통신 규약. JSON-RPC, stdio/HTTP | `mcp_server.py`가 tool registry를 MCP로 노출 |
| function calling (tool use) | LLM이 주어진 tool 목록 중 무엇을 어떤 인자로 부를지 고르는 모델 기능. MCP와는 다른 층 | Day 5 Agent |
| tool 정의 | name + description + inputSchema(JSON Schema) (+ 어노테이션) | tool registry |
| 입력 검증 | 확률적으로 인자를 만드는 LLM의 잘못된 값을 실행 전에 막음 | pydantic 입력 모델 |
| 실행 오류를 결과로 반환 | 예외 대신 `{ok: false, error}`를 돌려줘 LLM이 읽고 대응하게 함 | `call_tool` |
| 호출 로그 | 어떤 tool을 어떤 값으로 불렀고 결과가 어땠는지 기록 | `tool_calls` 테이블 |

### 개념 상세 메모

#### 1. MCP란, 기존 API와의 차이

- AI(LLM)가 외부 데이터와 도구를 **표준화된 규격**으로 탐색·호출하도록 만든 오픈소스 통신 규약
- 기존 API는 개발자가 서비스마다 연결 코드를 짠다. MCP는 서버가 tool 목록을 표준 형식으로 내놓으면 어떤 클라이언트든 같은 방식으로 쓴다
- 키워드: USB-C 표준, N × M → N + M (모델 N개 × 서비스 M개를 각각 잇던 것을 표준 하나로)
- 보충 — 층을 구분하기
  - "LLM이 tool을 골라 부르는 능력"은 MCP가 아니라 모델의 **function calling** 기능이다
  - MCP는 그 tool 목록을 표준 형식으로 **제공**(`tools/list`)하고 **호출**(`tools/call`)하는 규약이다
  - 정확히는 클라이언트(Claude Desktop, 우리 Agent)가 서버에서 목록을 받아 LLM에게 보여 주고, LLM은 그중에서 고른다
- 이 프로젝트: REST API(`/api/posts`)는 **브라우저**용, tool은 **LLM**용. 같은 `posts_repo`를 쓰지만 부르는 쪽이 다르다

#### 2. tool 정의에 필요한 것

LLM은 코드를 보지 않고 명세만 보고 "언제, 어떤 값으로 부를지" 판단한다.

| 요소 | 내용 |
| --- | --- |
| name | 직관적인 동사 + 목적어 (`get_post`, `detect_duplicate`) |
| description | 호출 조건, 용도, 주의사항 |
| inputSchema | JSON Schema. 타입, 필수 여부, 형식 예시 |
| 어노테이션 | 읽기 전용인지, 위험한 작업인지 힌트 |

- 보충
  - description은 사실상 **프롬프트**다. "언제 쓰지 말아야 하는지"까지 적는다. 예) `detect_duplicate`: 새 글 초안이 기존 글과 겹치는지 확인할 때. 일반 질문 답변에는 쓰지 않음
  - 우리 4개 tool은 모두 **읽기 전용**이다. `suggest_tags`도 추천만 하고 저장하지 않는다 → 사용자 승인 단계는 필요 없다

#### 3. 입력 검증이 tool에서 더 중요한 이유

- 호출자가 고정된 코드가 아니라 **확률적으로 값을 만드는 LLM**이다
  - 환각으로 인한 형식 오류, 없는 ID 생성을 막는다
  - 프롬프트 인젝션 공격을 막는다
  - 에러 메시지가 LLM의 다음 재시도 지침이 된다 (자가 수정, self-correction)
- 보충 — 이 프로젝트에서
  - REST와 같은 **pydantic**으로 검증한다. 검증 실패 `details`가 그대로 LLM의 재시도 힌트가 된다
  - 정할 것: `post_id: "19"`(문자열)를 받아 줄지. pydantic 기본은 변환해서 받아 준다, 엄격하게 하려면 `strict`
  - SQL 인젝션은 파라미터 바인딩(`?`)으로 막고 있다 (Day 1)

#### 4. 실패를 예외 대신 `{ok: false, error}`로 돌려주는 이유

- 예외를 던지면 Agent 루프가 거기서 죽는다. LLM은 무슨 일이 있었는지 모른 채 끝난다
- 실패를 **결과로** 돌려주면 LLM이 "post 999는 없음"을 읽고 다른 tool을 부르거나 실패 이유를 답변에 적을 수 있다 → Day 5 명세 "tool 실패 시 실패 이유를 최종 답변에 반영"
- MCP 스펙의 구분
  - 프로토콜 오류(없는 tool 이름 등) → JSON-RPC 오류
  - tool 실행 오류(없는 글 등) → 정상 응답에 `isError: true`를 붙여 LLM이 보게 한다
- 실행 제어와 에러 설계
  - 비가역 작업(결제, 삭제)은 실행 전 사용자 승인(Human-in-the-loop)
  - 실패 시 단순 코드(400) 대신 AI가 이해할 수 있는 구체적 수정 가이드를 돌려줘야 같은 실수를 반복하는 무한 루프를 막는다
  - 키워드: 사용자 승인, 실행 한도 제한, 친절한 에러 메시지

#### 5. 호출 로그에 남길 것과 이유

- 무엇을: trace_id, 모델·추론 근거, 도구명·입력값, 결과·에러, 응답 시간(latency), 토큰 사용량, 승인 여부
- 왜
  - 코드 버그와 AI 판단 오류를 구분한다
  - tool 설명(description)을 개선한다
  - 무한 루프와 비용 폭증을 막는다
  - 보안 감사 추적
- 보충 — 범위 나누기: 모델, 추론 근거, 토큰은 **Day 5 Agent 로그** 쪽. tool은 누가 부르든 같게 동작해야 하므로 tool 로그에는 tool 자체 정보만 남긴다

| 컬럼 | 내용 |
| --- | --- |
| `id`, `created_at` | 기본 |
| `run_id` | Day 5 Agent 실행 ID (지금은 비워 둠) = trace_id |
| `tool`, `args`(JSON) | 무엇을 어떤 값으로 |
| `ok`, `error_code` | 성공 여부, 실패 이유 |
| `duration_ms` | 응답 시간 |

#### 6. LLM을 쓰는 tool과 안 쓰는 tool을 나눈 이유

- 임베딩으로 해결하면 LLM API 호출 토큰 비용을 아낄 수 있다
- 보충
  - **일관성과 테스트**: `get_post`, `search_posts`, `detect_duplicate`는 같은 입력이면 늘 같은 결과 → 테스트에서 결과를 그대로 비교할 수 있다. `suggest_tags`는 LLM이라 실행마다 다를 수 있어 FakeLLM으로 고정해 테스트한다 (Day 3 해 본 것 6번)
  - **속도**: 임베딩 1회 + 코사인 계산이 LLM 생성보다 빠르다
  - **LLM이 필요한 곳**: 태그 추천은 "새 텍스트를 만들어 내는" 일이라 검색만으로는 안 된다. 판단·생성이 필요한 곳에만 LLM을 쓴다
  - 임베딩 API도 호출 비용은 있다. 다만 LLM 생성보다 훨씬 싸고, 문서 쪽 벡터는 미리 색인해 두어 질문 1개만 임베딩하면 된다

### 데이터 흐름 따라가기

**입력**: 사용자 "운영체제 태그 글 중에 최근 거 3개 보여줘"

**단계별 변화**

1. (연결 시 1번) 호스트(Claude Code)가 `tools/list` → tool 4개의 name / description / inputSchema를 저장
2. 호스트가 질문 + tool 목록을 LLM에 전달 (LLM은 기억이 없어서 **매 요청마다** 다시 보냄)
3. LLM이 `search_posts {"tag": "운영체제", "limit": 3}`을 고름 ← function calling
4. 호스트 → 서버 `tools/call` → `call_tool`: 검증 → `list_posts` → 로그(`run_id="mcp"`)
5. 결과 JSON → LLM → 답변

**출력**: #35, #13, #12 (최신순). "최근"은 인자 없이 기본 정렬로 해결

### 해 본 것

- MCP 클라이언트로 smoke test: tool 4개 조회, `get_post 19` 정상, `get_post 999` → `POST_NOT_FOUND` + `is_error=True`, `search_posts` 정상
- Claude Code에 연결해 실제 질문 → `search_posts` 하나만 골라 호출. description 예시("'운영체제 태그 글'처럼")와 질문이 거의 같아서 바로 선택

### 막힌 지점과 해결 과정

**막힌 지점**

- 로직을 다 짜다 보니 바텀업이 됨. 목표는 "MCP 활용"인데 SQL·문자열 처리에 시간을 씀
- `claude mcp add` → `command not found` (VS Code 확장이라 CLI 없음), 터미널에 `/mcp` 입력
- VS Code의 예전 버퍼(붙여 넣은 `call_tool`)가 디스크 구현과 달라 혼동

**확인 과정**

- 탑다운으로 전환: 로직은 맡기고 바로 MCP 서버 → 연결 → 실험
- CLI 대신 프로젝트 루트 `.mcp.json`으로 등록, `/mcp`는 채팅창 명령
- File: Revert File로 디스크 내용 다시 불러오기

**정리**

- MCP 학습의 핵심은 로직이 아니라 "LLM이 무엇을 보고 tool을 고르는가"(description, 스키마, 오류 응답)

### 참고 기록

| 출처 | 참고한 내용 | 확인 방법 |
| --- | --- | --- |
| [Anthropic - Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp) | tool 정의·결과가 컨텍스트를 차지하는 문제, 코드 실행으로 줄이기 | 검색 요약 (원문 미확인) |
| [Notion MCP 토큰 분석](https://pub.towardsai.net/dont-copy-notion-s-mcp-server-71-of-its-tool-tokens-are-unused-copies-97f1bd184fc2) | tool 24개 정의 약 17,140토큰 → 안 쓰는 `$defs` 제거 후 4,945 | 검색 요약 |
| 공식 `mcp` SDK 2.3.0 소스 | low-level `Server(on_list_tools, on_call_tool)`, `stdio_server` | `.venv` 패키지 코드 직접 확인 |
| 팀 공유 문서 | [MCP 실전 적용 가이드](https://claude.ai/artifact/ARVGJAts8wCHRvj3bcPqGY) | |

### 코드 없이 답할 질문들

**1. MCP는 REST API와 뭐가 다른가?**
- 하는 일은 같다(같은 `posts_repo`). 부르는 쪽이 개발자 코드가 아니라 LLM이라, 서버가 `tools/list`로 스스로를 설명한다
- `mcp_server.py` ≈ Flask 앱(통신), `call_tool` ≈ 라우트 함수(검증·실행·오류)

**2. LLM은 자연어만 아는데 `tools/list`를 어떻게 아나?**
- LLM은 모른다. 호스트 프로그램이 `tools/list`를 보내고, 받은 목록을 LLM 프롬프트에 넣는다
- LLM은 정해진 형식으로 "이 tool 불러 줘"를 출력하고(function calling), 호스트가 그걸 `tools/call`로 바꾼다
- MCP = 호스트 ↔ 서버 규약 / function calling = LLM 안의 판단

**3. tool 목록은 매번 보내나?**
- 서버에 묻는 건 연결 시 1번. LLM에는 매 요청마다 다시 넣는다 (LLM은 상태가 없음)
- tool 1번 호출 = LLM 호출 2번 (고르기 → 결과 보고 답하기)

**4. inputSchema에는 뭐가 들어 있나?**
- 그 tool 하나의 인자 정보만: 이름, 타입, 제한(1~20, 최대 길이), 필수 여부, 짧은 설명
- 로직, DB 구조, 결과 형식은 없음. DB 스키마와 다른 것
- `tools/list`에만 실리고, `tools/call`에는 인자 값만 간다

**5. "스키마 정리"가 뭐야?**
- tool 정의 = 이름 + description + 입력 스키마. 매 요청마다 LLM 입력에 들어가니까 설명은 짧게, 안 쓰는 인자·중복 타입은 뺀다
- 예) Notion 로컬 서버: tool마다 공통 `$defs`를 통째로 복사 → 각 tool이 참조하는 정의만 남기자 약 71% 감소

**6. 그럼 처음부터 안 넣으면 되잖아?**
- 내 서버면 맞다. 그래도 많은 이유: REST/OpenAPI 자동 생성, 공개 서버라 전 기능 노출, 공통 타입 복붙
- 남의 서버는 slim 버전이나 래핑으로 줄인다

**7. 토큰을 줄이는 방법은?**
- 필요한 것만, 필요할 때: 스킬(메타데이터만 먼저), 코드 실행(중간 결과를 코드 안에서 처리), tool 수·스키마 줄이기, 결과에 limit
- 스킬은 MCP 대체가 아니다. MCP = 연결, 스킬 = 언제 어떻게 쓸지 지침

**8. RAG와 MCP는 어떻게 엮이나?**
- RAG 검색 함수를 tool로 등록하면 MCP로 부를 수 있다. 이미 `detect_duplicate`가 Day 3 `search`를 쓴다
- "RAG가 필요한지"는 MCP가 아니라 LLM이 description을 보고 판단한다 (Agentic RAG)
- tool은 청크만 돌려주고 답은 부른 LLM이 쓴다 (LLM 두 번 = 비용 두 배)
- 고정 RAG(`/api/ask`)는 예측 가능하고 근거 기준이 확실, Agentic RAG는 유연하지만 호출 수가 들쭉날쭉

**9. 태그 추천은 어떻게 동작하나?**
- 많이 쓰인 태그 30개 + 글 → LLM(쉼표로만 답하라는 규칙) → `parse_tags`로 정리(`#` 제거, 30자 초과·중복 제거, max_tags개)
- 기존 태그를 보여 주는 이유: "OS / 운영체제" 같은 중복 태그 방지. 추천만 하고 저장하지 않는다

**10. 시스템 지침은 RAG와 MCP가 같은가?**
- 아니다. LLM을 부르는 목적마다 따로 (RAG `SYSTEM_PROMPT`, `SUGGEST_TAGS_SYSTEM`, Day 5 Agent용). MCP 자체에는 시스템 지침이 없다

**11. MCP 라이브러리를 쓰나?**
- 공식 `mcp` SDK의 low-level `Server` + `stdio_server`. 통신·JSON-RPC는 SDK, 검증·오류·로그는 우리 `call_tool`
- 고수준 API `MCPServer`(mcp 1.x의 FastMCP, `@mcp.tool()` 데코레이터로 자동 스키마)도 있지만, 이미 pydantic 스키마와 `call_tool`이 있어 그대로 연결

**12. 태그 추천은 결국 많이 쓰인 태그를 돌려주는 것 아닌가?**
- 아니다. 인기 태그 30개는 고를 수 있는 단어장이고, LLM이 글을 읽고 맞는 것을 고른다. 없으면 새로 만든다
- 예) "TCP 3-way handshake" → `네트워크, TCP` (운영체제가 1등 태그여도 안 붙음)
- 한계: 31등 이하 태그는 LLM이 못 봐서 비슷한 새 태그가 생길 수 있다. 목록 앞쪽으로 치우칠 수 있다

**13. suggest_tags는 언제 쓰나?**
- 새 글을 올리기 전, 태그를 정할 때 (글쓰기 화면 버튼 / MCP 대화 / Day 5 "올리기 전 점검"에서 `detect_duplicate` 다음)
- 조회·검색할 때와 실제 저장할 때는 쓰지 않는다 (추천만 함)

**14. 비슷한 글 확인은 RAG인가, LLM이 전부 읽고 판단하나?**
- RAG의 검색(R)만 쓰고 LLM은 안 쓴다: 초안 임베딩 1번 → 미리 색인한 청크와 코사인 유사도 → 글당 1개, 0.70 이상 → 1등 점수로 high / possible / none
- LLM이 전부 읽으면: 매번 모든 글이 토큰으로 나가고, 느리고, 결과가 흔들리고, 글이 많아지면 컨텍스트에 안 들어간다
- 패턴: **넓게 찾기는 임베딩, 좁혀진 후보 판단은 LLM** (MCP에서는 부른 LLM이 후보를 보고 필요하면 `get_post`로 원문 확인)

### README로 옮길 것

- 배운 점: MCP는 기존 로직 앞에 붙이는 "LLM용 API 계층". 로직을 `call_tool`에 모아 두면 테스트·MCP·Agent가 같은 코드를 쓴다
- 한계점 / 개선 아이디어:
  - `DUPLICATE_HIGH_SCORE=0.85`는 임시값. 실제 Gemini 점수 분포로 다시 정해야 함
  - stdio라 로컬에서만 동작. 배포하려면 Streamable HTTP + 인증 필요
  - RAG 검색 tool(`search_knowledge`) 미구현. 추가하면 고정 RAG와 Agentic RAG 비교 가능
  - 태그 추천 후보가 인기순 30개라 하위 태그를 못 봄 → 임베딩으로 비슷한 글을 찾아 그 글들의 태그를 후보로 주면 개선 가능
