"""요청 본문 검증 (Spring의 DTO + @Valid 역할).

검증 실패 시 pydantic.ValidationError가 발생하고, errors.py에서 400 응답으로 바뀐다.
Day 4 MCP tool 입력값 검증에도 같은 방식을 쓸 예정이다.
"""
from pydantic import BaseModel, ConfigDict, Field, field_validator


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
