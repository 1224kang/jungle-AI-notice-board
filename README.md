# jungle-AI-notice-board

jungle 13기 4팀 AI 응용한 게시판 레포지토리입니다.

정글 학습 Q&A 게시판에 RAG, MCP, Agent 기반 AI 도우미를 붙이는 프로젝트입니다.

## 진행 상황

| Day | 목표 | 상태 |
| --- | --- | --- |
| 1 | 게시판 웹앱 기본 구현 (목록·상세·작성·댓글) | ✅ |
| 2 | LLM API 연결, 게시글 → RAG 문서 변환 | ⬜ |
| 3 | RAG 질의응답 (`/api/rag/ask`) | ⬜ |
| 4 | MCP tool 구현 | ⬜ |
| 5 | Agent + 통합 시나리오 (`/api/agent/run`) | ⬜ |

## 사용 기술

- Frontend: HTML + CSS + JavaScript (fetch)
- Backend: Flask 3, pydantic 2 (요청 검증)
- Database: SQLite
- Test: pytest

## 실행 방법

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env    # 필요하면 값 수정
python seed.py          # 주의: 기존 DB를 지우고 seed 데이터 35개를 다시 넣습니다
python app.py           # http://localhost:5000

pytest                  # API 테스트
```

### 환경 변수

| 이름 | 설명 | 기본값 |
| --- | --- | --- |
| `DATABASE_PATH` | SQLite 파일 경로 | `instance/board.db` |
| `OPENAI_API_KEY` | LLM API 키 (Day 2부터) | - |

## 폴더 구조

```
app.py            Flask 앱 생성, 블루프린트 등록
config.py         환경 변수 로드
schemas.py        요청 검증 모델 (pydantic)
errors.py         공통 오류 응답
routes/           API 엔드포인트 (Controller)
  posts.py        게시글·댓글 API
  ai.py           RAG·Agent API (Day 3·5에 구현, 지금은 501)
db/               DB 접근 (Repository)
  database.py     연결, 스키마
  posts_repo.py   게시글·댓글 쿼리
seed/posts.json   seed 게시글 35개
seed.py           seed 스크립트
static/           웹 화면 (HTML/CSS/JS)
tests/            API 테스트
```

## 웹 화면

| 경로 | 화면 | 기능 |
| --- | --- | --- |
| `/` | 게시글 목록 | 제목·작성자·태그·작성일·댓글 수, 검색, 태그 필터 |
| `/post.html?id=1` | 게시글 상세 | 본문, 태그, 댓글 목록·작성, AI 요약 버튼 |
| `/write.html` | 게시글 작성 | 작성자·제목·본문·태그 입력 후 저장, AI로 점검 버튼 |
| `/assistant.html` | AI 도우미 | 질문 입력, 답변, 참고 게시글 목록 |

AI 버튼들은 화면과 API 연결까지만 해 두었고, 지금은 "Day N에 구현 예정" 메시지를 보여줍니다.

## API

| Method | Path | 역할 |
| --- | --- | --- |
| GET | `/api/posts?tag=&q=` | 게시글 목록 (태그·키워드 필터 선택) |
| GET | `/api/posts/<id>` | 게시글 상세 (태그, 댓글 포함) |
| POST | `/api/posts` | 게시글 작성 |
| POST | `/api/posts/<id>/comments` | 댓글 작성 |
| POST | `/api/rag/ask` | 게시판 데이터 기반 질문 답변 (Day 3) |
| POST | `/api/agent/run` | Agent 실행 (Day 5) |

게시글 작성 요청 예시:

```json
{ "title": "문맥 교환 비용이 헷갈려요", "body": "...", "author": "student01", "tags": ["운영체제", "문맥교환"] }
```

오류 응답 형식 (모든 API 공통):

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "입력값이 올바르지 않습니다.",
    "details": [{ "field": "title", "message": "String should have at least 1 character" }]
  }
}
```

| 상태 코드 | code | 상황 |
| --- | --- | --- |
| 400 | `INVALID_JSON` | 요청 본문이 JSON 객체가 아님 |
| 400 | `VALIDATION_ERROR` | 필수 값 누락, 길이 초과, 태그 형식 오류 |
| 404 | `POST_NOT_FOUND` | 없는 게시글 |
| 501 | `NOT_IMPLEMENTED` | 아직 구현하지 않은 AI 기능 |

## 데이터 구조

```
posts      (id, title, body, author, created_at)
comments   (id, post_id → posts, author, body, created_at)
tags       (id, name UNIQUE, 대소문자 무시)
post_tags  (post_id → posts, tag_id → tags)   게시글-태그 N:M
```

API 응답은 과제 명세의 JSON 형태(`tags` 배열, `comments` 배열 포함)로 조립해서 돌려줍니다.

### seed 데이터 (게시글 35개, 댓글 66개)

뒤 단계의 AI 기능을 테스트할 수 있게 주제를 구성했습니다.

| 주제 | 이후 활용 |
| --- | --- |
| 프로세스·스레드·문맥 교환 글 여러 개 | 중복 글 탐지, 통합 시나리오 |
| 운영체제·네트워크·알고리즘 Q&A | RAG 질의응답 |
| 긴 회고 글 (malloc, Pintos, RAG) | chunk 분할 |
| 이번 주(12/7~) RAG·MCP·Agent 글 집중 | 주간 리포트 |
| 댓글 논쟁이 있는 글 2개 | 운영자 보조 |
