"""Agent와 MCP가 공유하는 도구 목록, 입력 검증, 실행 및 오류 처리."""
import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass
from time import monotonic

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.tools import board

logger = logging.getLogger(__name__)


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class SearchArgs(Arguments):
    query: str = Field(min_length=1, max_length=1000, description="검색할 질문")


class DraftArgs(Arguments):
    title: str = Field(max_length=100, description="초안 제목. 없으면 빈 문자열")
    body: str = Field(min_length=1, max_length=5000, description="초안 본문")


class PostArgs(Arguments):
    post_id: int = Field(ge=1, le=2147483647, description="조회할 게시글 번호")


class ActiveArgs(Arguments):
    days: int = Field(default=7, ge=1, le=90, description="최근 며칠간의 댓글을 집계할지 지정")
    limit: int = Field(default=3, ge=1, le=5, description="가져올 글 수")


@dataclass(frozen=True)
class Tool:
    handler: Callable[..., dict]
    arguments: type[Arguments]

    def declaration(self) -> dict:
        return {
            "name": self.handler.__name__,
            "description": self.handler.__doc__ or "",
            "input_schema": self.arguments.model_json_schema(),
        }


TOOLS = {
    tool.handler.__name__: tool
    for tool in (
        Tool(board.search_posts, SearchArgs),
        Tool(board.detect_duplicate, DraftArgs),
        Tool(board.suggest_tags, DraftArgs),
        Tool(board.get_post_comments, PostArgs),
        Tool(board.get_active_posts, ActiveArgs),
    )
}


def list_tools() -> list[dict]:
    return [tool.declaration() for tool in TOOLS.values()]


def failure(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


def _execute(name: str, args: dict, allowed: Collection[str] | None) -> dict:
    tool = TOOLS.get(name)
    if tool is None:
        return failure("UNKNOWN_TOOL", "등록되지 않은 도구입니다.")
    if allowed is not None and name not in allowed:
        return failure("TOOL_NOT_ALLOWED", "이 요청에서 사용할 수 없는 도구입니다.")
    try:
        inputs = tool.arguments.model_validate(args)
    except ValidationError as exc:
        errors = [
            f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}"
            for e in exc.errors(include_input=False)
        ]
        return failure("INVALID_INPUT", " / ".join(errors))

    try:
        return {"ok": True, "data": tool.handler(**inputs.model_dump())}
    except board.ToolError as exc:
        return failure(exc.code, str(exc))
    except HTTPException as exc:
        return failure(f"GEMINI_{exc.status_code}", str(exc.detail))
    except Exception as exc:
        logger.error("tool=%s exception=%s", name, type(exc).__name__)
        return failure("INTERNAL_ERROR", "도구 실행 중 오류가 발생했습니다.")


def call_tool(name: str, args: dict, *, source: str, allowed: Collection[str] | None = None) -> dict:
    started = monotonic()
    result = _execute(name, args, allowed)
    logger.info("source=%s tool=%r status=%s duration_ms=%d", source, name,
                result.get("error", {}).get("code", "ok"), (monotonic() - started) * 1000)
    return result
