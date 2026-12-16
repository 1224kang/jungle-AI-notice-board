from fastapi import APIRouter

from app.agent.agent import run_agent
from app.agent.review import review_post
from app.schemas.agent import AgentRequest, AgentRes, ReviewRequest, ReviewRes

agent = APIRouter(prefix="/api/agent")


# async def가 아니라 def예요. run_agent는 Gemini를 기다리는 동안 멈춰 있는 함수라서,
# def로 두면 FastAPI가 별도 스레드에서 돌려 다른 요청을 막지 않아요.
# Gemini 실패(429/503 등)는 gemini_post가 HTTPException으로 바꿔 두어서, 그대로 {"detail": ...}로 나가요.
@agent.post("/chat", tags=["agent"], response_model=AgentRes)
def chat(req: AgentRequest):
    result = run_agent(req.message.strip())
    return AgentRes(
        answer=result.answer,
        request_type=result.request_type,
        tools_used=result.tools_used,
        steps=result.steps,  # dict에 있는 result 키는 AgentStep에 없어서 응답에서 빠져요
        hit_max_steps=result.hit_max_steps,
    )


# 글 쓰기 화면의 "AI로 점검" 버튼 (통합 시나리오)
@agent.post("/review", tags=["agent"], response_model=ReviewRes)
def review(req: ReviewRequest):
    return review_post(req)
