"""요청 본문 검증 (Spring의 DTO + @Valid 역할).

검증 실패 시 pydantic.ValidationError가 발생하고, errors.py에서 400 응답으로 바뀐다.
Day 4 MCP tool 입력값 검증에도 같은 방식을 쓴다. (아래 "Day 4: tool 입력" 부분)
"""
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class PostCreate(_Base):
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=10_000)
    author: str = Field(min_length=1, max_length=50)
    tags: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, tags: list[str]) -> list[str]:
        cleaned: list[str] = []
        for tag in tags:
            tag = tag.strip().lstrip("#")
            if not tag:
                continue
            if len(tag) > 30:
                raise ValueError(f"태그는 30자 이하여야 합니다: {tag[:30]}...")
            if tag.lower() not in (t.lower() for t in cleaned):
                cleaned.append(tag)
        return cleaned


class CommentCreate(_Base):
    author: str = Field(min_length=1, max_length=50)
    body: str = Field(min_length=1, max_length=2_000)


class RagAsk(_Base):
    question: str = Field(min_length=1, max_length=500)


class AgentRun(_Base):
    """POST /api/agent/run 요청. request만 필수, 나머지는 화면이 아는 맥락(글쓰기 초안, 보고 있는 글)."""

    request: str = Field(min_length=1, max_length=2_000)
    title: str | None = Field(default=None, max_length=200)
    body: str | None = Field(default=None, max_length=10_000)
    post_id: int | None = Field(default=None, ge=1)


# ---------- Day 4: tool 입력 ----------
# Field(description=...)은 model_json_schema()의 inputSchema에 그대로 들어가 LLM이 읽는다.
# 숫자가 "19"처럼 문자열로 와도 pydantic 기본 동작대로 19로 바꿔 받는다. (REST API와 같음)


class GetPostArgs(_Base):
    post_id: int = Field(ge=1, description="조회할 게시글 ID (1 이상)")


class SearchPostsArgs(_Base):
    query: str | None = Field(default=None, max_length=100, description="제목·본문에 들어 있는 키워드")
    tag: str | None = Field(default=None, max_length=30, description="태그 이름 하나 (예: 운영체제)")
    since: date | None = Field(default=None, description="이 날짜 이후 작성 (YYYY-MM-DD, 포함)")
    until: date | None = Field(default=None, description="이 날짜까지 작성 (YYYY-MM-DD, 포함)")
    limit: int = Field(default=10, ge=1, le=20, description="최대 개수 (1~20)")

    @model_validator(mode="after")
    def check_period(self):
        if self.since and self.until and self.since > self.until:
            raise ValueError("since는 until보다 늦을 수 없습니다.")
        return self


class DetectDuplicateArgs(_Base):
    title: str = Field(min_length=1, max_length=200, description="새 글 초안의 제목")
    body: str = Field(min_length=1, max_length=10_000, description="새 글 초안의 본문")


class SuggestTagsArgs(_Base):
    title: str = Field(min_length=1, max_length=200, description="글 제목")
    body: str = Field(min_length=1, max_length=10_000, description="글 본문")
    max_tags: int = Field(default=3, ge=1, le=5, description="추천할 태그 최대 개수 (1~5)")


class CreatePostDraftArgs(_Base):
    content: str = Field(min_length=1, max_length=10_000, description="사용자가 쓰려는 글 내용 (대충 쓴 메모여도 된다)")
    title: str | None = Field(default=None, max_length=200, description="사용자가 정한 제목 초안 (없으면 생략)")
    max_tags: int = Field(default=3, ge=1, le=5, description="추천할 태그 최대 개수 (1~5)")
