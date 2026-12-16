from typing import Any, Literal

from pydantic import BaseModel, Field


class AgentRequest(BaseModel):
    # agent.html의 입력창 maxlength(1000)와 맞췄어요
    message: str = Field(min_length=1, max_length=1000)


class AgentStep(BaseModel):
    step: int                  # 몇 바퀴째에 부른 도구인지 (한 바퀴에 여러 개면 같은 숫자)
    tool: str
    args: dict[str, Any]
    status: str                # "ok" | "error" | "skipped"
    error: str | None = None   # 실패하거나 건너뛴 이유


class AgentRes(BaseModel):
    answer: str                # 끝에 "사용한 도구:" 목록이 붙어 있어요
    request_type: str
    tools_used: list[str]
    steps: list[AgentStep]     # 도구 결과(result)는 길어서 응답에는 빼고, 로그에만 남겨요
    hit_max_steps: bool


# 글 쓰기 화면 "AI로 점검"
class ReviewRequest(BaseModel):
    title: str = Field(default="", max_length=100)   # 초안이라 제목은 비어 있어도 돼요
    body: str = Field(min_length=1, max_length=5000)
    tags: list[str] = []


class ReviewPost(BaseModel):
    id: int
    title: str
    reason: str


class ReviewRecommendation(BaseModel):
    action: Literal["new_post", "comment"]
    target_post_id: int | None = None   # comment일 때 댓글을 달 글
    target_title: str | None = None
    reason: str


class ReviewRes(BaseModel):
    duplicate_level: Literal["high", "medium", "low"]
    duplicate_reason: str
    related_posts: list[ReviewPost]
    recommendation: ReviewRecommendation
    improved_titles: list[str]
    tags: list[str]
    summary: str               # 끝에 "사용한 도구:" 목록이 붙어 있어요
    tools_used: list[str]
    steps: list[AgentStep]
