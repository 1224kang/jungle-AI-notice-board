## Day 5 - 2026-12-16

### 오늘 목표

- 자연어 요청을 분류하고, 적절한 tool을 순서대로 골라 실행한 뒤 최종 답변을 만드는 Agent 흐름 구현 및 이해 (`POST /api/agent/run`, `GET /api/agent/runs/<run_id>`)
- 브라우저에서 통합 시나리오(글 초안 → "AI로 점검" → 중복 판단·추천 제목·태그·참고 글 → 저장) 시연

### 구현된 구조 요약

| 파일 | 핵심 함수 | 하는 일 |
| --- | --- | --- |
| `routes/ai.py` | `agent_run`, `agent_run_log` | 요청 검증(`AgentRun`), `ToolContext` 생성 후 Agent 실행 및 로그 조회 |
| `services/agent.py` | `classify`, `classify_by_rules` | 요청을 5가지 유형(`qa`, `duplicate_check`, `writing`, `summary`, `weekly_report`)으로 분류 + 요청 문장에서 글 초안 추출 (LLM 1회, 실패 시 규칙) |
| | `make_draft`, `extract_draft_text` | 초안 우선순위 `form`(화면 입력) > `llm`(분류 때 추출) > `rules`(정규식 폴백) |
| | `plan_next`, `default_next_step` | 다음 호출할 tool(또는 `final`) 결정. LLM 실패 시 유형별 기본 계획으로 폴백 |
| | `run_rag`, `call_tool` | RAG 및 5개 tool 실행, 결과를 `observations` / `errors`로 수집 |
| | `finalize`, `fallback_answer` | 수집한 도구 결과를 종합해 최종 답변 및 제안 생성. 최종 LLM 실패 시 도구 결과만으로 답 구성 |
| | `run_agent`, `save_run` | 전체 루프 제어(최대 횟수·반복 방지) 및 `agent_runs` 테이블 저장 |
| `services/tools.py` | `create_post_draft_tool` (신규) | 메모 → 새 제목 + 본문 구조 + 태그 초안. 기존 제목과 같으면 `warnings` |
| | `similar_post_tags` (신규) | 초안과 비슷한 글들의 태그를 태그 추천 후보로 제공 (`suggest_tags`, `create_post_draft` 공용) |
| | `parse_json_object`, `copies_existing_title` | LLM JSON 파싱, 기존 제목 베끼기 검사 (Agent와 공용) |
| `services/llm.py` | `ask_llm`, `is_transient` | 503/429 일시 오류면 1초·3초 쉬고 재시도 (총 3회) |
| `db/database.py` | `agent_runs` 테이블 | Agent 실행 1회 = 1행. 각 tool 호출은 `tool_calls.run_id`로 연결 |
| `static/js/common.js` | `renderAgentResult`, `linkPostRefs` | Agent 결과 공통 표시 (중복 배지, 추천 제목/본문/태그, 참고 글, 사용 tool, 실행 과정) |
| `static/js/write.js` | "AI로 점검", "적용" 버튼 | 통합 시나리오. 추천 제목·본문·태그를 입력란에 채운 뒤 저장 |
| `static/js/assistant.js` | AI 도우미 → Agent | 예시 버튼 5개, "RAG만 사용(Day 3 비교용)" 체크박스 |
| `static/js/post.js` | AI 요약 버튼 | Agent `summary` 유형 호출 (`post_id` 전달) |

![에이전트 흐름도](agent_flow.svg)


### 핵심 개념 정리

| 개념 | 한 줄 정의 | 이 프로젝트에서 쓰인 곳 |
| --- | --- | --- |
| `ctx.llm` (역할 분리) | LLM을 호출하는 공통 통로. 단계마다 `system` 프롬프트만 바꿔 여러 번 호출 | `classify`, `plan_next`, `finalize`, `suggest_tags`, `create_post_draft` |
| 폴백(Fallback) | LLM 호출 실패나 JSON 파싱 실패 시 미리 정한 규칙으로 대체 실행 | `classify_by_rules`, `default_next_step`, `extract_draft_text`, `fallback_answer` |
| Agent vs 기존 API | 기존 API는 1기능 1호출, Agent는 AI가 도구를 선택·조합해 종합 답변 생성 | `run_agent` 루프 |
| `finalize` 가공 | 도구가 모은 날것(JSON)을 사람이 읽을 수 있는 문장·제안으로 편집 | `finalize` (`qa`는 `rag_answer` 그대로 재사용) |
| 반복 방지 안전장치 | 무한 루프와 비용 낭비를 막기 위한 호출 횟수·중복 제어 | `seen_calls`, `MAX_SAME_TOOL=2`, `AGENT_MAX_STEPS=5` |
| 프롬프트 = LLM이 보는 전부 | LLM은 DB를 직접 못 본다. 코드가 프롬프트에 넣어 준 텍스트만 본다 | `observations_text()`가 tool 결과를 `[도구 결과]`로 붙임 |
| MCP SDK | MCP 프로토콜(JSON-RPC over stdio)을 대신 처리해 주는 공식 라이브러리 (`mcp` 2.3.0) | `mcp_server.py` 한 곳 |
| pydantic | 타입 힌트로 규칙을 선언하면 런타임에 검증·변환하고 JSON Schema까지 만들어 주는 라이브러리 | `schemas.py` (REST 검증, tool 입력 검증, LLM용 tool 스키마) |

### 개념 상세 메모

#### 1. `ctx.llm`을 여러 번 부르는 이유 (질문 파악 vs 행동 결정 vs 답변 정리)
- `ctx.llm`은 특정 작업 전용이 아니라 **LLM과 대화하는 공통 함수**다.
- Agent는 같은 `ctx.llm`을 목적에 따라 `system` 프롬프트만 바꿔가며 호출한다.
  1. `classify()`: 요청 유형 5가지 중 하나를 고르고, 글 초안 내용(`draft`)도 같이 뽑게 함 (질문 파악)
  2. `plan_next()`: 도구 명세 + 실행 이력 + 권장 단계를 주고 다음 tool 또는 `final`을 JSON으로 고르게 함 (행동 결정)
  3. `finalize()`: 모아온 도구 결과를 보고 최종 한국어 답변 JSON을 쓰게 함 (종합 정리)

#### 2. 키워드 규칙 분류(`classify_by_rules`)와 `default_next_step`
- LLM이 API 오류(`LLMError`)를 내거나 JSON 형식을 어겼을 때 Agent가 바로 죽지 않도록 두는 **비상용 백업(폴백)**이다.
- `classify_by_rules()`: 공백 제거 후 `"중복"`, `"요약"`, `"이번주"` 같은 키워드와 `post_id`/`has_draft` 여부로 유형을 판별한다.
- `default_next_step()`: 유형별로 미리 정해둔 권장 순서(`duplicate_check` → `detect_duplicate` → `get_post` → `create_post_draft` 등)를 대신 반환한다.

#### 3. 기존 API 호출과 Agent의 차이
- 실제로 DB를 조회하거나 임베딩을 검색하는 알맹이는 기존 함수(`posts_repo`, `call_tool`, `answer_question`)와 같다.
- 차이는 **판단 주체와 조합**이다. 기존 API는 클라이언트가 정해진 엔드포인트를 직접 부르지만, Agent는 자연어를 보고 **AI가 여러 도구를 순서대로 조합**한다.

#### 4. `finalize()`는 왜 LLM을 또 부르나? (도구별 LLM 사용 여부 포함)
- **`qa` 유형**: `rag_answer` 도구 자체가 이미 LLM 답변을 만들어 오므로 `finalize()`에서 LLM을 **다시 부르지 않고 그대로 반환**한다.
- **그 외 유형**: `get_post`, `search_posts`, `detect_duplicate` 등은 문장이 아니라 **원재료(JSON 데이터)**만 돌려준다. 따라서 `finalize()`가 이 데이터들을 모아 사람이 읽기 좋은 답변·제안(`new_post`/`comment`)으로 가공한다.
- 도구별 외부 호출

  | 도구 | DB | 임베딩 | LLM |
  | --- | --- | --- | --- |
  | `get_post`, `search_posts` | O | | |
  | `detect_duplicate` | O | O | |
  | `suggest_tags` | O | O (비슷한 글 태그) | O |
  | `create_post_draft` | O | O (비슷한 글 태그) | O |

#### 5. 같은 도구를 또 부르면 안 되는 이유 (`seen_calls`, `MAX_SAME_TOOL`)
- **완전 동일 `(tool, args)` 금지(`seen_calls`)**: LLM이 실패 원인을 무시하고 같은 인자로 재시도하는 무한 루프를 막는다. 같은 입력이면 결과도 같으므로 시간·비용 낭비만 된다.
- **같은 도구 최대 2회(`MAX_SAME_TOOL = 2`)**: 다른 인자로 비교 조회(예: 후보 글 2개 확인)까지는 허용하되, 특정 도구만 반복하며 `AGENT_MAX_STEPS`(기본 5회)를 소진하는 헛돌기를 차단한다.

#### 6. MCP SDK는 어디에 썼나
- **`mcp_server.py` 한 파일에서만** 쓴다. 게시판 tool을 **외부 AI 클라이언트(Claude Code 등)에 MCP 서버로 열어 주는 통로**다.
  - `mcp.server.lowlevel.Server`: `on_list_tools`, `on_call_tool` 핸들러 등록
  - `mcp.server.stdio.stdio_server`: stdin/stdout으로 JSON-RPC 주고받기
  - `mcp_types`: `Tool`, `CallToolResult` 같은 프로토콜 메시지 타입 (`mcp` 설치 시 같이 깔리는 패키지)
- `.mcp.json`에 등록되어 Claude Code에서 `mcp__notice-board__*` tool로 실제 호출된다. 이 경로의 호출은 `tool_calls.run_id = "mcp"`.
- **웹 Agent와 테스트는 SDK를 거치지 않는다.** `services/tools.call_tool()`을 파이썬 함수로 직접 부른다. 그래서 Agent는 엄밀히 MCP 클라이언트가 아니라, **MCP 서버와 같은 tool 정의·같은 `call_tool`을 공유**하는 구조다.

```
               services/tools.py (TOOLS, list_tools, call_tool)
                 ▲                  ▲
                 │ 함수 호출         │ 함수 호출
     mcp_server.py (MCP SDK)   services/agent.py
                 ▲                  ▲
                 │ stdio JSON-RPC   │ HTTP
       Claude Code 등             브라우저 /api/agent/run
```

#### 7. tool 목록(`TOOLS`, `list_tools`, `call_tool`)을 왜 직접 만들었나
- 고수준 API(`MCPServer`, mcp 1.x의 FastMCP)는 `@mcp.tool()` 데코레이터만 붙이면 함수 이름·docstring·타입 힌트를 읽어 **tool 목록과 스키마를 자동으로 만든다.** 목록이 없는 게 아니라 프레임워크가 대신 만드는 것.
  - 같은 방식: `fastmcp`(별도 패키지), Anthropic SDK `@beta_tool`, OpenAI Agents SDK `@function_tool`, LangChain `@tool`, `google-genai`의 함수 그대로 넘기기
- 직접 만든 이유
  1. tool을 쓰는 곳이 MCP 서버, 웹 Agent, 테스트 세 군데 → SDK 객체에 묶이지 않는 **공용 등록표 하나**로 공유
  2. 입력 검증·오류 코드·`tool_calls` 로그를 `call_tool()` **한 곳에서** 처리 → 어느 통로로 불러도 똑같이 적용
  3. Agent 프롬프트의 `[사용 가능한 도구]`도 `list_tools()` 결과를 그대로 씀
  4. 가짜 LLM·임베딩을 `ToolContext`로 넣어 프로세스·async 없이 테스트
  5. MCP가 결국 `tools/list` + `tools/call` 두 요청이라는 걸 직접 짜 보며 이해
- 대가: 코드가 조금 더 길다 (핸들러 2개 + 타입 변환)
- 참고: **FastMCP ≠ FastAPI.** FastAPI 스타일(데코레이터 + 타입 힌트)을 따라 이름만 비슷하게 지은 MCP 서버 라이브러리. mcp 2.x에서 이름이 `MCPServer`로 바뀌었고, 예전 경로 `mcp.server.fastmcp`를 import하면 오류가 난다.

#### 8. pydantic
- 타입 힌트로 규칙을 선언하면 **실행 중에 실제로 검사·변환**한다. (일반 클래스의 타입 힌트는 검사하지 않음)
  - 검증: `GetPostArgs(post_id=0)` → `ValidationError` (`ge=1`)
  - 변환: `post_id="19"` → `19`, `str_strip_whitespace=True`로 앞뒤 공백 제거
  - 스키마: `model_json_schema()` → JSON Schema (`Field(description=...)`이 그대로 들어감)
- **한 번 선언한 규칙이 세 군데에서 쓰인다.**
  - REST 요청 검증 (`errors.py`가 `ValidationError` → 400)
  - tool 입력 검증 (`call_tool` → `INVALID_ARGUMENTS` + 필드별 `details`)
  - LLM에게 주는 tool 입력 스키마 (`list_tools`)

#### 9. 태그 추천 로직: 인기 태그 → 비슷한 글의 태그
- `popular_tags`는 추천 결과가 아니라 **LLM에게 보여 주는 "고를 수 있는 태그 목록"**이다. 글과 관련된 태그를 고르는 건 LLM. 목적은 **표기 통일**(`네트워크` / `network` / `네트워킹`으로 흩어지지 않게).
- 문제: 태그 58개 중 상위 30개만 넣었는데, 사용 횟수 1인 태그가 많아 30위 경계가 **가나다순으로 잘렸다** → `가상메모리` 같은 태그가 후보에서 빠짐.
- 개선 (`similar_post_tags`): 초안을 임베딩해 비슷한 글 5개(유사도 ≥ 0.70)를 찾고 **그 글들의 태그**를 `[비슷한 글의 태그]`로, 인기 태그 15개를 `[기존 태그]`로 함께 넘긴다.

  | 초안 | 비슷한 글의 태그 (실제 임베딩) |
  | --- | --- |
  | TCP 3-way handshake가 왜 필요한지 궁금하다 | 네트워크, TCP, 소켓 |
  | 가상 메모리 페이지 교체 (LRU vs FIFO) | 운영체제, 가상메모리, 페이징 |
  | 김치찌개 맛있게 끓이는 법 | (없음 → 인기 태그만) |
- 임베딩이 없거나 실패하면 빈 목록 → 인기 태그만으로 추천. 태그 추천은 보조 기능이라 검색 실패로 tool 전체를 실패시키지 않는다.

#### 10. 제목 추천: LLM은 기존 글 제목을 어떻게 보나
- LLM에 넘어가는 건 **API 호출 한 번의 `system` 규칙 + `prompt` 텍스트가 전부**다. 기존 글 제목도 tool 결과에 들어 있을 때만 프롬프트에 포함된다.
  - `writing`: 기존 제목 없음 (초안만)
  - `duplicate_check`: `detect_duplicate` 후보 제목 + `get_post` 본문·댓글
- 무엇을 프롬프트에 넣을지는 **코드가 정한다**(`observations_text()`). RAG가 검색 결과를 context로 넣는 것과 같은 원리.
- 처음엔 제목을 `finalize`(최종 답변 LLM)가 답변과 함께 만들었다 → 최종 LLM이 503으로 실패하면 제목이 빠지고, tool이 아니라 MCP로 못 부르고 `tool_calls`에도 안 남았다. → **`create_post_draft` tool로 분리** (아래 11번).
- 기존 제목 베끼기 방지는 두 겹: 프롬프트 규칙("기존 제목을 그대로/살짝만 바꿔 쓰지 않는다") + 코드 검사(`copies_existing_title`, 공백·문장부호 무시하고 DB 전체 제목과 비교). 코드 검사는 **완전히 같은 제목만** 잡는다.

#### 11. `create_post_draft` tool (명세 8번 MCP tool 중 하나)
- 입력 `{content, title?, max_tags?}` → 출력 `{title, body, tags, warnings}`
- LLM 1회로 제목·본문·태그를 함께 받는다 (`suggest_tags` 자리를 대체하므로 Agent 전체 호출 수는 그대로).
- 본문 구조: `## 궁금한 점` / `## 지금까지 이해한 것` / `## 헷갈리는 부분`. **사용자가 쓴 내용만 옮기고, 없는 칸은 `(여기에 작성)`**으로 남기도록 규칙을 줬다 (지어내기 방지).
- 기존 제목과 같으면 실패가 아니라 `warnings`로 알려 주고 판단은 사용자에게.
- 등록표에 한 줄 추가했더니 MCP 서버(`list_tools`)와 Agent 프롬프트(`tool_specs`)에 **자동으로** 노출됐다 → 7번에서 등록표를 직접 만든 이점을 체감.

#### 12. 요청 문장에서 글 초안 뽑기: 정규식 → LLM
- 처음엔 `extract_draft_text()`가 정규식으로 끝의 부탁하는 말("~글을 쓰려는데", "제목과 태그 추천해줘", "올려도 될까요")을 잘랐다. 패턴에 없는 표현, 앞에 붙은 부탁은 못 자른다.
- **분류 LLM 호출 하나에서 유형과 초안을 같이** 받도록 바꿨다 (호출 수 증가 없음).
  `{"type": "writing", "draft": "3-way handshake가 왜 2번이 아니라 3번인지 궁금합니다"}`
- 정규식은 LLM 실패 시 폴백으로 남겼다. 실행 로그 첫 줄에 `요청 분석: writing (분류 llm), 초안 출처 llm: ...`으로 누가 정했는지 남는다.

#### 13. 요약(AI 요약 버튼)은 어떻게 동작하나
- 별도 요약 알고리즘은 없다. `get_post`가 그 글의 제목·본문·태그·댓글 전체를 DB에서 읽고, `finalize`가 그걸 프롬프트에 붙여 **"요지, 댓글 흐름, 결론으로 요약해"라고 LLM에 시키는 것이 전부**.
- 상세 화면은 요청 문장을 `"이 게시글 댓글 흐름을 정리해줘"`로 고정하고 보고 있는 `post_id`만 같이 보낸다. 사용자가 입력할 것은 없다.
- 한계: tool 결과를 4000자에서 자르므로 아주 긴 글·댓글은 뒷부분이 빠진다. 요약이 tool이 아니라 MCP로 부를 수 없다 (`summarize_thread` tool로 분리하면 해결).

### 데이터 흐름 따라가기

**입력**: 글쓰기 화면 본문 `"프로세스와 스레드 차이를 공부했는데 문맥 교환 비용이 아직 헷갈립니다."` + "AI로 점검"
(요청 문장은 화면 코드가 `"이 질문을 게시판에 새 글로 올려도 될까? ..."`로 고정해서 보낸다)

**단계별 변화**

1. **분석 (`classify`)**: LLM → `duplicate_check`. 화면이 본문을 보냈으므로 초안 출처 `form`
2. **루프 1**: `detect_duplicate(초안)` → `{"level": "possible", "candidates": [#4 (0.84), #13 (0.82), #35 (0.79)]}`
3. **루프 2**: 1등 후보 `get_post({"post_id": 4})` → 4번 글 본문·댓글 3개
4. **루프 3**: `create_post_draft({"content": 본문})` → 새 제목, 본문 구조, 태그 `[운영체제, 문맥교환, 스레드]`
5. **루프 종료**: `plan_next`가 `{"action": "final"}`
6. **최종 정리 (`finalize`)**: LLM이 중복 설명과 `suggestion` 작성. 제목·본문·태그는 tool 결과를 그대로 사용
7. **저장**: `agent_runs` 1행 + `tool_calls` 3행 (같은 `run_id`)
8. **화면**: 중복 배지, 제안, 참고 글, 추천 제목/본문/태그 + "적용" 버튼 → 사용자가 적용 후 저장

**출력**: `answer`, `related_posts`, `duplicate`, `suggested_title`, `suggested_body`, `suggested_tags`, `suggestion`, `warnings`, `tools_used`, `errors`, `steps`, `run_id`

(실제 로그 기준 수치. 같은 초안을 "올려도 될까요?"까지 붙여 보내도 후보 순서는 같았다)

### 막힌 지점과 해결 과정

**1. 최종 답변 단계에서 Gemini 503 (서버 혼잡)**
- 증상: 도구는 다 성공했는데 답변 자리에 실패 안내와 Gemini 오류 JSON 원문이 그대로 노출
- 해결
  - `ask_llm`: 503/429면 1초·3초 쉬고 재시도
  - `fallback_answer`: 최종 LLM이 실패해도 도구 결과(중복 수준, 후보 글, 추천 제목·태그)로 답 구성
  - `friendly_error`: 오류 원문 대신 "AI 서버가 혼잡해서 응답하지 못했습니다 (503)" 한 줄
- 정리: **판단은 LLM, 사실 전달은 코드**로 나눠 두면 LLM이 죽어도 핵심 결과는 남는다

**2. 화면에 `#39` 게시글 링크가 생김**
- 원인: HTML escape 후에 `#숫자`를 링크로 바꿔서 `&#39;`(작은따옴표 엔티티)가 링크가 됨
- 해결: 원문에서 `#숫자`를 먼저 찾고 나머지 조각만 escape (`linkPostRefs`)

**3. AI 도우미에서 "올려도 될까요?"가 근거 부족으로 나옴**
- 원인: AI 도우미 화면이 아직 Day 3 RAG(`/api/rag/ask`)만 부르고 있었다. RAG는 "올려도 되나"에 게시글 내용으로 답할 수 없다고 판단
- 해결: AI 도우미를 Agent로 연결. 비교용으로 "RAG만 사용" 체크박스를 남김 → 같은 질문을 RAG와 Agent로 비교 시연 가능
- 고친 뒤에도 예전 화면이 보이면 브라우저 캐시(Cmd+Shift+R)·서버 재시작 확인

**4. 글쓰기 보조에서 기존 글 제목을 그대로 추천**
- 원인: 요청 문장 전체가 초안이 됐고, 최종 LLM 규칙에 "기존 제목 금지"가 없었고, 코드 검사도 없었다
- 해결: 초안 추출(→ 이후 LLM으로), 프롬프트 규칙, `copies_existing_title` 코드 검사, 최종적으로 `create_post_draft` tool 분리

**5. 글쓰기 화면이 초안을 서버에 못 보내고 있었다**
- 원인: Day 1 때 만든 `write.js`가 `{draft: {...}}`로 보내는데 서버 스키마는 `title`, `body`
- 해결: 스키마에 맞춰 수정

### 테스트 방법

- 자동: `.venv/bin/python -m pytest -q` (가짜 LLM, 161개)
- 브라우저: 글쓰기 "AI로 점검", AI 도우미 예시 버튼 5개, 상세 화면 "AI 요약"
- 로그: 결과 하단 "실행 로그" 링크 또는
  `sqlite3 instance/board.db "select type, status, tools_used from agent_runs order by created_at desc limit 5;"`

### 참고 기록

| 출처 | 참고한 내용 | 확인 방법 |
| --- | --- | --- |
| 설치된 `mcp` 2.3.0 소스 | `mcp/server/fastmcp.py`: "FastMCP was renamed to MCPServer" | `.venv` 패키지 코드 직접 확인 |
| `instance/board.db` | 태그 58개, 사용 1회 태그가 상위 30 경계를 가나다순으로 자름 | sqlite3로 집계 |
| `agent_runs` 로그 | 중복 점검 실제 후보 #4/#13/#35와 점수, 503 발생 단계 | `/api/agent/runs/<run_id>` |

### README로 옮길 것

- 배운 점:
  - Agent의 핵심은 도구를 새로 만드는 것이 아니라, 기존 도구(DB/검색/RAG)를 LLM의 판단 루프(`plan_next` → `call_tool` → `finalize`)로 엮고, 폴백(`classify_by_rules`, `default_next_step`)과 반복 제한(`seen_calls`, `MAX_SAME_TOOL`)으로 안정성을 확보하는 데 있음
  - LLM은 프롬프트에 넣어 준 것만 본다. 무엇을 넣을지(검색 결과, tool 결과, 비슷한 글의 태그)를 코드가 고르는 게 RAG·Agent 품질을 좌우함
  - tool 등록표를 SDK 밖에 두니 MCP 서버·Agent·테스트가 같은 검증·로그를 공유했고, tool 하나 추가가 등록표 한 줄로 끝났음
  - 판단은 LLM, 사실 전달은 코드: LLM이 실패해도 tool 결과(중복 수준, 추천 제목·태그)는 남도록 설계
- 한계점 / 개선 아이디어:
  - 현재 도구 호출 횟수 제한(`MAX_SAME_TOOL=2`)이 전역 고정이라, 여러 글을 비교해야 하는 복합 질의에서는 유연성이 떨어질 수 있음
  - Agent 1회에 Gemini 호출 4~7회 → 무료 한도에서 503/429가 잦음. 고정 경로 유형은 `plan_next`를 건너뛰면 줄일 수 있음
  - 중복 점검 흐름에서 `detect_duplicate`와 `create_post_draft`가 같은 초안을 각각 임베딩함 (재사용 가능)
  - 요약은 tool이 아니라 `finalize`의 일부 → `summarize_thread` tool로 분리하면 MCP 노출·실패 내성·논쟁 판단(운영자 보조)까지 가능
  - 기존 제목 베끼기 코드 검사는 완전 일치만 잡음 (유사도 검사는 임베딩 비용 추가)
  - 웹 Agent는 MCP 프로토콜이 아니라 함수 직접 호출. MCP 클라이언트(`ClientSession`) 데모 스크립트로 보완 가능
