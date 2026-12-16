"""Day 5: 자연어 요청을 받아 tool을 골라 쓰며 최종 답을 만드는 Agent.

흐름 (명세 9번)
    요청 이해      classify()        → 유형(qa / duplicate_check / writing / summary / weekly_report) + 글 초안 추출 (LLM 1회)
    필요한 작업    DEFAULT_PLANS     → 유형별 권장 순서 (LLM 판단이 실패했을 때의 기본값)
    tool 선택      plan_next()       → LLM이 다음 행동을 JSON으로 고른다 {"action": "tool"|"final", ...}
    tool 실행      call_tool()       → Day 4 공통 처리 (검증·오류·로그). RAG는 "rag_answer" 행동으로 부른다
    결과 확인      observation 요약을 다음 판단 프롬프트에 넣는다
    최종 답변      finalize()        → 답변 + 사용한 tool 목록 + 실패 이유

안전장치
    - 최대 반복   config.AGENT_MAX_STEPS 번 tool을 실행하면 멈추고 최종 답변으로 간다.
    - 반복 방지   같은 (tool, args) 조합을 다시 고르면 실행하지 않고 최종 답변으로 간다.
                 같은 tool은 인자가 달라도 MAX_SAME_TOOL 번까지만.
    - 실패 반영   실패한 tool은 errors에 모으고 최종 답변 끝에 이유를 붙인다.
    - 로그       agent_runs에 한 행 (각 tool 호출은 tool_calls.run_id로 연결)

LLM은 ctx.llm(prompt, system=...)만 쓴다. 테스트에서는 가짜 LLM을 넣는다.
"""
import json
import re
import sqlite3
import time
import uuid
from datetime import date, datetime, timedelta
from typing import Any

import config
from services.llm import LLMError
from services.rag import answer_question
from services.tools import TOOLS, ToolContext, call_tool, copies_existing_title, parse_json_object

MAX_SAME_TOOL = 2

# ---------- 요청 유형 ----------

REQUEST_TYPES = {
    "qa": "게시판 글을 근거로 질문에 답하거나 관련 글을 찾아 달라는 요청",
    "duplicate_check": "새 글 초안을 올려도 되는지, 비슷한 글이 이미 있는지 확인해 달라는 요청",
    "writing": "글의 제목이나 태그를 추천하거나 다듬어 달라는 요청",
    "summary": "특정 게시글과 댓글 흐름을 요약해 달라는 요청",
    "weekly_report": "최근(이번 주) 게시판에서 많이 나온 주제를 알려 달라는 요청",
}

CLASSIFY_SYSTEM = (
    "너는 게시판 도우미 Agent의 요청 분석기다. 요청 유형을 고르고, 사용자가 쓰려는 글 내용(draft)을 뽑는다.\n"
    "[유형]\n"
    + "\n".join(f"- {k}: {v}" for k, v in REQUEST_TYPES.items())
    + "\n\n[draft 규칙]\n"
    "- duplicate_check, writing일 때만 채운다. 다른 유형이면 null.\n"
    "- 사용자가 게시판에 올리려는 글의 내용만 남긴다. \"올려도 될까요\", \"제목과 태그를 추천해줘\", "
    "\"~글을 쓰려는데\" 같은 부탁하는 말은 뺀다.\n"
    "- 내용을 요약하거나 새로 지어내지 말고 사용자가 쓴 표현을 그대로 쓴다. 글 내용이 없으면 null.\n\n"
    "반드시 JSON 객체 하나만 답한다. 코드 블록, 설명은 쓰지 않는다.\n"
    '{"type": "<유형 이름>", "draft": "<글 내용 또는 null>"}'
)


def classify_by_rules(request: str, has_draft: bool, post_id: int | None) -> str:
    """LLM 없이 키워드로 분류한다. LLM 분류가 실패하거나 이상한 답을 줄 때 쓴다."""
    text = request.replace(" ", "")
    if any(w in text for w in ("올려도", "중복", "비슷한글", "이미있", "점검")):
        return "duplicate_check"
    if any(w in text for w in ("요약", "정리해", "댓글흐름")) and (post_id or re.search(r"\d+번", text)):
        return "summary"
    if any(w in text for w in ("이번주", "주간", "많이나온", "리포트", "트렌드")):
        return "weekly_report"
    if any(w in text for w in ("제목", "태그")) and ("추천" in text or has_draft):
        return "writing"
    return "qa"


def classify(ctx: ToolContext, request: str, has_draft: bool, post_id: int | None) -> dict:
    """요청 유형과 글 초안 내용을 LLM 한 번으로 뽑는다.

    출력  {"type": 유형, "classified_by": "llm"|"rules", "draft": str|None, "draft_by": "llm"|"rules"|None}

    LLM이 실패하면 유형은 classify_by_rules(), 초안은 extract_draft_text()(정규식)로 대신한다.
    LLM이 JSON 대신 유형 이름만 답해도 유형은 읽고, 초안만 정규식으로 뽑는다.
    """
    hint = []
    if has_draft:
        hint.append("사용자가 작성 중인 글 초안(제목·본문)이 따로 함께 왔다.")
    if post_id:
        hint.append(f"사용자는 게시글 {post_id}번을 보고 있다.")
    prompt = f"[요청]\n{request}\n\n[맥락]\n{' '.join(hint) or '없음'}\n\n분석 JSON:"

    rtype, draft = None, None
    try:
        answer = ctx.llm(prompt, system=CLASSIFY_SYSTEM, temperature=0.0, max_tokens=300)
        data = parse_json_object(answer)
        if data and data.get("type") in REQUEST_TYPES:
            rtype = data["type"]
            if isinstance(data.get("draft"), str) and data["draft"].strip():
                draft = data["draft"].strip()[:10_000]
        else:
            rtype = next((name for name in REQUEST_TYPES if name in answer), None)
    except LLMError:
        pass

    if rtype is None:
        return {"type": classify_by_rules(request, has_draft, post_id), "classified_by": "rules",
                "draft": None, "draft_by": None}
    return {"type": rtype, "classified_by": "llm", "draft": draft, "draft_by": "llm" if draft else None}


# ---------- 유형별 기본 계획 ----------

def find_post_id(text: str) -> int | None:
    m = re.search(r"(\d+)\s*번", text) or re.search(r"#(\d+)", text)
    return int(m.group(1)) if m else None


def draft_tool_args(state: dict) -> dict:
    """create_post_draft 인자. 사용자가 화면에서 제목을 직접 썼을 때만 title을 넘긴다."""
    draft = state["draft"]
    args = {"content": draft["body"]}
    if state["draft_source"] == "form" and draft.get("user_title"):
        args["title"] = draft["user_title"]
    return args


def default_next_step(rtype: str, state: dict) -> dict:
    """유형별 권장 순서에서 아직 안 한 다음 단계. 다 했으면 {"action": "final"}.

    LLM 판단이 JSON으로 안 읽히거나 쓸 수 없는 행동을 골랐을 때 이걸로 대신한다.
    """
    done = {s["tool"] for s in state["steps"] if s.get("tool")}
    obs = state["observations"]

    if rtype == "qa":
        if "rag_answer" not in done:
            return {"action": "tool", "tool": "rag_answer", "args": {"question": state["request"]}}

    elif rtype == "duplicate_check":
        if "detect_duplicate" not in done:
            return {"action": "tool", "tool": "detect_duplicate",
                    "args": {"title": state["draft"]["title"], "body": state["draft"]["body"]}}
        cands = (obs.get("detect_duplicate") or {}).get("candidates") or []
        if cands and "get_post" not in done:
            return {"action": "tool", "tool": "get_post", "args": {"post_id": cands[0]["id"]}}
        if "create_post_draft" not in done:
            return {"action": "tool", "tool": "create_post_draft", "args": draft_tool_args(state)}

    elif rtype == "writing":
        if "create_post_draft" not in done:
            return {"action": "tool", "tool": "create_post_draft", "args": draft_tool_args(state)}

    elif rtype == "summary":
        post_id = state["post_id"]
        if "get_post" not in done:
            # post_id가 없으면 검증 오류(INVALID_ARGUMENTS)가 나고, 그 이유가 최종 답변에 반영된다.
            return {"action": "tool", "tool": "get_post", "args": {"post_id": post_id} if post_id else {}}

    elif rtype == "weekly_report":
        if "search_posts" not in done:
            since = (date.today() - timedelta(days=7)).isoformat()
            return {"action": "tool", "tool": "search_posts", "args": {"since": since, "limit": 20}}

    return {"action": "final", "thought": "권장 단계를 모두 마쳤다."}


# ---------- 다음 행동 판단 (LLM) ----------

PLAN_SYSTEM = """너는 정글 학습 게시판의 도우미 Agent다. 사용자 요청을 처리하기 위해 다음 행동 하나를 고른다.
규칙:
1. 반드시 JSON 객체 하나만 답한다. 코드 블록, 설명 문장은 쓰지 않는다.
   tool을 쓸 때   {"thought": "왜 이 tool인지 한 문장", "action": "tool", "tool": "<이름>", "args": {...}}
   끝낼 때       {"thought": "왜 충분한지 한 문장", "action": "final"}
2. [사용 가능한 도구]에 있는 이름과 입력 형식만 쓴다.
3. 이미 같은 인자로 실행한 도구는 다시 부르지 않는다. 실패한 도구를 같은 인자로 다시 부르지 않는다.
4. [권장 다음 단계]가 있으면 특별한 이유가 없는 한 따른다.
5. 답을 만들 정보가 모였으면 final을 고른다.
"""

RAG_TOOL_SPEC = {
    "name": "rag_answer",
    "description": "게시판 글을 임베딩으로 검색해서 근거와 출처가 있는 답변을 만든다. 게시판 지식 질문에 쓴다.",
    "input_schema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
}


def tool_specs() -> list[dict]:
    specs = [RAG_TOOL_SPEC]
    for t in TOOLS.values():
        schema = t.args_model.model_json_schema()
        specs.append({"name": t.name, "description": t.description,
                      "input_schema": {"properties": schema.get("properties", {}),
                                       "required": schema.get("required", [])}})
    return specs


def history_text(state: dict) -> str:
    if not state["steps"]:
        return "아직 없음"
    lines = []
    for s in state["steps"]:
        if s.get("tool"):
            status = "성공" if s["ok"] else "실패"
            lines.append(f"{s['step']}. {s['tool']}({json.dumps(s['args'], ensure_ascii=False)}) → {status}: {s['summary']}")
        else:
            lines.append(f"{s['step']}. {s['summary']}")
    return "\n".join(lines)


def plan_next(ctx: ToolContext, state: dict) -> dict:
    """LLM에게 다음 행동을 묻는다. 읽을 수 없는 답이면 기본 계획으로 대신한다."""
    suggestion = default_next_step(state["type"], state)
    context = []
    if state["draft"]:
        context.append(f"글 초안 제목: {state['draft']['title']}\n글 초안 본문: {state['draft']['body']}")
    if state["post_id"]:
        context.append(f"보고 있는 게시글 ID: {state['post_id']}")
    prompt = (
        f"[사용자 요청]\n{state['request']}\n\n"
        f"[요청 유형]\n{state['type']}: {REQUEST_TYPES[state['type']]}\n\n"
        f"[맥락]\n{chr(10).join(context) or '없음'}\n\n"
        f"[사용 가능한 도구]\n{json.dumps(tool_specs(), ensure_ascii=False)}\n\n"
        f"[지금까지 한 일]\n{history_text(state)}\n\n"
        f"[권장 다음 단계]\n{json.dumps(suggestion, ensure_ascii=False)}\n\n"
        "다음 행동 JSON:"
    )
    try:
        decision = parse_json_object(ctx.llm(prompt, system=PLAN_SYSTEM, temperature=0.0, max_tokens=400))
    except LLMError:
        decision = None

    valid_names = {"rag_answer", *TOOLS}
    if not decision or decision.get("action") not in ("tool", "final"):
        return suggestion | {"planner": "default"}
    if decision["action"] == "tool":
        if decision.get("tool") not in valid_names or not isinstance(decision.get("args", {}), dict):
            return suggestion | {"planner": "default"}
        decision.setdefault("args", {})
    return decision | {"planner": "llm"}


# ---------- tool 실행 ----------

def run_rag(ctx: ToolContext, args: dict, run_id: str) -> dict:
    """RAG도 tool처럼 {"ok", "tool", "result"|"error"} 모양으로 돌려주고 tool_calls에 남긴다."""
    from services.tools import log_tool_call

    start = time.perf_counter()
    question = args.get("question")
    error = None
    result = None
    if not isinstance(question, str) or not question.strip():
        error = {"code": "INVALID_ARGUMENTS", "message": "question이 비어 있습니다."}
    else:
        try:
            result = answer_question(ctx.conn, question.strip()[:500], ctx.embedder, ctx.llm)
        except LLMError as e:
            error = {"code": "LLM_ERROR", "message": f"외부 AI 호출에 실패했습니다: {e}"}
        except Exception:
            error = {"code": "INTERNAL_ERROR", "message": "RAG 실행 중 오류가 발생했습니다."}
    log_tool_call(ctx.conn, "rag_answer", args, error is None, error and error["code"],
                  int((time.perf_counter() - start) * 1000), run_id)
    ctx.conn.commit()
    if error:
        return {"ok": False, "tool": "rag_answer", "error": error}
    return {"ok": True, "tool": "rag_answer", "result": result}


def summarize_observation(tool: str, res: dict) -> str:
    """다음 판단 프롬프트와 로그에 넣을 짧은 요약."""
    if not res["ok"]:
        return f"{res['error']['code']}: {res['error']['message']}"
    r = res["result"]
    if tool == "detect_duplicate":
        cands = ", ".join(f"#{c['id']} {c['title']}({c['score']})" for c in r["candidates"]) or "없음"
        return f"중복 가능성 {r['level']}, 후보: {cands}"
    if tool == "get_post":
        return f"#{r['id']} {r['title']} (댓글 {len(r['comments'])}개)"
    if tool == "search_posts":
        return f"{r['count']}개: " + ", ".join(f"#{p['id']} {p['title']}" for p in r["posts"][:5])
    if tool == "create_post_draft":
        warn = f" (주의: {r['warnings'][0]})" if r["warnings"] else ""
        return f"초안 제목: {r['title']}, 태그: {', '.join(r['tags'])}{warn}"
    if tool == "suggest_tags":
        return "추천 태그: " + ", ".join(r["tags"])
    if tool == "rag_answer":
        return f"답변 생성, 출처 {len(r['sources'])}개"
    return "완료"


# ---------- 최종 답변 ----------

def friendly_error(message: str) -> str:
    """외부 API 오류 원문(JSON 덩어리)을 사용자가 읽을 수 있는 한 줄로."""
    if any(m in message for m in ("503", "UNAVAILABLE", "overloaded")):
        return "AI 서버가 혼잡해서 응답하지 못했습니다. (503, 잠시 후 다시 시도)"
    if any(m in message for m in ("429", "RESOURCE_EXHAUSTED")):
        return "AI 호출 한도를 넘었습니다. (429, 잠시 후 다시 시도)"
    if "API_KEY" in message or "API key" in message:
        return "AI API 키가 없거나 올바르지 않습니다."
    return message if len(message) <= 120 else message[:120] + "…"


def fallback_answer(state: dict) -> str:
    """최종 답변 LLM이 실패했을 때 도구 결과만으로 만드는 답. 판단 근거는 그대로 보여 준다."""
    obs = state["observations"]
    lines = []
    dup = obs.get("detect_duplicate")
    if dup:
        level_text = {"high": "거의 같은 글이 이미 있습니다", "possible": "비슷한 글이 있습니다",
                      "none": "비슷한 글을 찾지 못했습니다"}[dup["level"]]
        lines.append(f"중복 점검: {level_text}.")
        for c in dup["candidates"][:3]:
            lines.append(f"- [#{c['id']} {c['title']}] (유사도 {c['score']:.2f})")
        if dup["level"] == "high":
            lines.append("기존 글에 댓글로 질문하는 것을 추천합니다.")
        else:
            lines.append("기존 글을 참고한 뒤 새 글로 올려도 좋습니다.")
    post = obs.get("get_post")
    if post and state["type"] == "summary":
        lines.append(f"[#{post['id']} {post['title']}] 댓글 {len(post['comments'])}개")
        for cm in post["comments"][:5]:
            lines.append(f"- {cm['author']}: {cm['body'][:80]}")
    if obs.get("create_post_draft"):
        lines.append(f"추천 제목: {obs['create_post_draft']['title']}")
        lines.append("추천 태그: " + ", ".join(obs["create_post_draft"]["tags"]))
    elif obs.get("suggest_tags"):
        lines.append("추천 태그: " + ", ".join(obs["suggest_tags"]["tags"]))
    found = obs.get("search_posts")
    if found and state["type"] == "weekly_report":
        lines.append(f"최근 7일 글 {found['count']}개를 찾았습니다.")
    return "\n".join(lines) or "도구 결과를 정리하지 못했습니다."


FINAL_SYSTEM = """너는 정글 학습 게시판의 도우미 Agent다. [도구 결과]만 근거로 사용자에게 한국어로 답한다.
규칙:
1. 반드시 JSON 객체 하나만 답한다. 코드 블록은 쓰지 않는다.
   {"answer": "사용자에게 보여 줄 답변", "suggested_title": "개선된 제목 또는 null", "suggestion": "new_post | comment | null"}
2. 게시글을 언급할 때는 [#ID 제목] 형식으로 쓴다.
3. 도구 결과에 없는 내용은 지어내지 않는다. 도구가 실패했으면 무엇을 확인하지 못했는지 솔직히 말한다.
4. 유형별로 꼭 포함할 것
   - duplicate_check: 중복 가능성 판단, 비슷한 글, 새 글로 올릴지(new_post) 기존 글에 댓글을 달지(comment) 제안,
                      개선된 제목(suggested_title), 추천 태그
   - writing: 개선된 제목(suggested_title)과 추천 태그
   - summary: 질문 요지, 댓글 흐름(누가 어떤 의견), 결론 또는 남은 쟁점
   - weekly_report: 많이 나온 주제(태그)와 대표 글
5. suggestion은 duplicate_check에서만 채우고, 다른 유형이면 null.
6. [도구 결과]에 create_post_draft가 있으면 제목·본문·태그는 화면에 따로 보이므로 answer에서 길게 반복하지 않고,
   suggested_title은 null로 둔다. create_post_draft가 없을 때만 [글 초안]으로 새 제목을 짓는다.
   기존 게시글 제목을 그대로 쓰거나 살짝만 바꿔 쓰지 않는다.
"""


def observations_text(state: dict) -> str:
    parts = []
    for s in state["steps"]:
        if not s.get("tool"):
            continue
        res = state["raw"][s["step"]]
        body = res["result"] if res["ok"] else {"error": res["error"]}
        parts.append(f"## {s['tool']} ({'성공' if res['ok'] else '실패'})\n{json.dumps(body, ensure_ascii=False, default=str)[:4000]}")
    return "\n\n".join(parts) or "없음"


def collect_related(state: dict) -> list[dict]:
    """도구 결과에 나온 게시글을 중복 없이 모은다. (참고 게시글 목록)"""
    related: dict[int, dict] = {}

    def add(pid: int, title: str, score: float | None = None):
        if pid not in related:
            related[pid] = {"id": pid, "title": title, "score": score}

    for s in state["steps"]:
        res = state["raw"].get(s["step"]) if s.get("tool") else None
        if not res or not res["ok"]:
            continue
        r = res["result"]
        if s["tool"] == "detect_duplicate":
            for c in r["candidates"]:
                add(c["id"], c["title"], c["score"])
        elif s["tool"] == "rag_answer":
            for src in r["sources"]:
                add(src["id"], src["title"])
        elif s["tool"] == "get_post":
            add(r["id"], r["title"])
        elif s["tool"] == "search_posts":
            for p in r["posts"][:5]:
                add(p["id"], p["title"])
    return list(related.values())


def tag_counts(posts: list[dict], top: int = 5) -> list[dict]:
    counts: dict[str, int] = {}
    for p in posts:
        for t in p.get("tags", []):
            counts[t] = counts.get(t, 0) + 1
    return [{"tag": t, "count": n} for t, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:top]]


def finalize(ctx: ToolContext, state: dict) -> dict:
    obs = state["observations"]
    result: dict[str, Any] = {
        "answer": "",
        "related_posts": collect_related(state),
        "duplicate": None,
        "suggested_title": None,
        "suggested_tags": (obs.get("suggest_tags") or {}).get("tags", []),
        "suggested_body": None,
        "suggestion": None,
        "warnings": [],
    }
    drafted = obs.get("create_post_draft")
    if "detect_duplicate" in obs:
        result["duplicate"] = {"level": obs["detect_duplicate"]["level"]}
    if "search_posts" in obs and state["type"] == "weekly_report":
        result["top_tags"] = tag_counts(obs["search_posts"]["posts"])

    # qa는 RAG 답변이 곧 최종 답이라 LLM을 한 번 더 부르지 않는다.
    if state["type"] == "qa" and "rag_answer" in obs:
        result["answer"] = obs["rag_answer"]["answer"]
    elif not any(s.get("tool") and state["raw"][s["step"]]["ok"] for s in state["steps"]):
        result["answer"] = "요청을 처리하는 데 필요한 정보를 도구로 가져오지 못했습니다."
    else:
        prompt = (
            f"[사용자 요청]\n{state['request']}\n\n[요청 유형]\n{state['type']}\n\n"
            + (f"[글 초안]\n제목: {state['draft']['title']}\n본문: {state['draft']['body']}\n\n" if state["draft"] else "")
            + (f"[주제 집계]\n{json.dumps(result.get('top_tags'), ensure_ascii=False)}\n\n" if result.get("top_tags") else "")
            + f"[도구 결과]\n{observations_text(state)}\n\n최종 답변 JSON:"
        )
        try:
            raw = ctx.llm(prompt, system=FINAL_SYSTEM, temperature=0.3, max_tokens=1200)
            data = parse_json_object(raw)
            if data and isinstance(data.get("answer"), str):
                result["answer"] = data["answer"]
                if (state["type"] in ("duplicate_check", "writing")
                        and isinstance(data.get("suggested_title"), str) and data["suggested_title"].strip()):
                    result["suggested_title"] = data["suggested_title"].strip()[:200]
                if data.get("suggestion") in ("new_post", "comment"):
                    result["suggestion"] = data["suggestion"]
            else:
                result["answer"] = raw.strip()
        except LLMError as e:
            state["errors"].append({"tool": "final_answer", "code": "LLM_ERROR", "message": friendly_error(str(e))})
            result["answer"] = fallback_answer(state)

    # 제목·본문·태그는 create_post_draft tool 결과가 우선. (최종 답변 LLM이 실패해도 남는다)
    if drafted:
        result["suggested_title"] = drafted["title"]
        result["suggested_body"] = drafted["body"]
        result["suggested_tags"] = drafted["tags"] or result["suggested_tags"]
        result["warnings"] = drafted["warnings"]

    # 추천 제목이 기존 글 제목을 그대로 가져온 것이면 버린다. (LLM 규칙만 믿지 않고 코드로 한 번 더)
    if result["suggested_title"] and not drafted:
        copied = copies_existing_title(ctx.conn, result["suggested_title"])
        if copied:
            state["steps"].append({"step": len(state["steps"]) + 1, "tool": None,
                                   "summary": f"추천 제목이 기존 #{copied} 글 제목과 같아서 제외함"})
            result["suggested_title"] = None

    # 중복 점검인데 LLM이 제안을 안 줬으면 중복 수준으로 정한다.
    if state["type"] == "duplicate_check" and result["suggestion"] is None and result["duplicate"]:
        result["suggestion"] = "comment" if result["duplicate"]["level"] == "high" else "new_post"

    # 실패 이유는 LLM에게 맡기지 않고 항상 답변 끝에 붙인다.
    if state["errors"]:
        lines = [f"- {e['tool']}: {e['message']} ({e['code']})" for e in state["errors"]]
        result["answer"] = result["answer"].rstrip() + "\n\n[처리하지 못한 단계]\n" + "\n".join(lines)
    return result


# ---------- 실행 로그 ----------

def save_run(conn: sqlite3.Connection, run_id: str, request: str, rtype: str, status: str,
             steps: list[dict], tools_used: list[str], answer: str, duration_ms: int) -> None:
    conn.execute(
        """
        INSERT INTO agent_runs (id, request, type, status, steps, tools_used, answer, duration_ms, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (run_id, request, rtype, status, json.dumps(steps, ensure_ascii=False, default=str),
         json.dumps(tools_used, ensure_ascii=False), answer, duration_ms,
         datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()


def get_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    return dict(row) | {"steps": json.loads(row["steps"]), "tools_used": json.loads(row["tools_used"])}


# ---------- 진입점 ----------

# 요청 문장 끝에 붙는 '부탁하는 말'. 글 내용이 아니므로 초안에서 뺀다.
REQUEST_TAIL_PATTERNS = [
    r"\s*(이|이런|이 내용의?)?\s*(질문|글)을?\s*(게시판에\s*)?(새\s*글로\s*)?올려도\s*(될까요?|되나요?|괜찮을까요?)\??\s*$",
    r"\s*(라는|는)?\s*(내용의?\s*)?(글|질문)을?\s*(쓰려는데|쓰려고\s*하는데|올리려는데|작성하려는데)\b.*$",
    r"[,.]?\s*(이\s*글의?\s*)?(제목|태그)(이랑|과|와|하고|,|\s)*(제목|태그)?\s*(좀\s*)?(추천|만들어|다듬어|정해).*$",
]


def extract_draft_text(request: str) -> str:
    """LLM 초안 추출이 실패했을 때 쓰는 대비책. 끝에 붙은 부탁하는 말을 정규식으로 뗀다.

    "TCP가 왜 필요한지 궁금하다는 글을 쓰려는데 제목과 태그를 추천해줘" → "TCP가 왜 필요한지 궁금하다"

    다 지워서 비면 원래 요청을 그대로 쓴다.
    """
    text = request.strip()
    for pattern in REQUEST_TAIL_PATTERNS:
        text = re.sub(pattern, "", text).strip()
    return text or request.strip()


def make_draft(request: str, title: str | None, body: str | None, llm_draft: str | None = None) -> tuple[dict, str]:
    """글 초안과 출처를 돌려준다.

    우선순위  화면이 보낸 제목·본문("form") > LLM이 요청에서 뽑은 내용("llm") > 정규식("rules")
    """
    if (body or "").strip() or (title or "").strip():
        source = "form"
        body = (body or "").strip() or (title or "").strip()
    elif llm_draft:
        source, body = "llm", llm_draft
    else:
        source, body = "rules", extract_draft_text(request)
    user_title = (title or "").strip() if source == "form" else ""
    title = user_title or body.splitlines()[0][:100]
    return {"title": title, "body": body, "user_title": user_title or None}, source


def run_agent(ctx: ToolContext, request: str, title: str | None = None, body: str | None = None,
              post_id: int | None = None, max_steps: int = config.AGENT_MAX_STEPS) -> dict:
    """Agent를 한 번 실행한다. 예외를 던지지 않고 항상 결과 dict를 돌려준다."""
    start = time.perf_counter()
    run_id = uuid.uuid4().hex[:12]
    has_draft = bool((title or "").strip() or (body or "").strip())
    analysis = classify(ctx, request, has_draft, post_id)
    rtype = analysis["type"]
    draft, draft_by = (make_draft(request, title, body, analysis["draft"])
                       if rtype in ("duplicate_check", "writing") else (None, None))

    state: dict[str, Any] = {
        "request": request,
        "type": rtype,
        "draft": draft,
        "draft_source": draft_by,
        "post_id": post_id or find_post_id(request),
        "steps": [],          # 로그용 (JSON으로 저장)
        "raw": {},            # step 번호 → tool 원본 응답
        "observations": {},   # tool 이름 → 마지막 성공 결과
        "errors": [],
    }
    analysis_summary = f"요청 분석: {rtype} (분류 {analysis['classified_by']})"
    if draft:
        analysis_summary += f", 초안 출처 {draft_by}: {draft['body'][:60]}"
    state["steps"].append({"step": 1, "tool": None, "summary": analysis_summary})

    seen_calls: set[str] = set()
    tool_counts: dict[str, int] = {}
    status = "completed"

    while True:
        executed = sum(1 for s in state["steps"] if s.get("tool"))
        if executed >= max_steps:
            status = "max_steps"
            state["steps"].append({"step": len(state["steps"]) + 1, "tool": None,
                                   "summary": f"최대 반복 횟수({max_steps})에 도달해 멈춤"})
            break

        decision = plan_next(ctx, state)
        if decision["action"] == "final":
            state["steps"].append({"step": len(state["steps"]) + 1, "tool": None,
                                   "thought": decision.get("thought"), "planner": decision.get("planner"),
                                   "summary": "최종 답변 작성으로 이동"})
            break

        tool, args = decision["tool"], decision["args"]
        key = f"{tool}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"
        if key in seen_calls or tool_counts.get(tool, 0) >= MAX_SAME_TOOL:
            status = "repeat_stopped"
            state["steps"].append({"step": len(state["steps"]) + 1, "tool": None, "planner": decision.get("planner"),
                                   "summary": f"{tool}을(를) 같은 방식으로 다시 부르려 해서 멈춤 (반복 방지)"})
            break
        seen_calls.add(key)
        tool_counts[tool] = tool_counts.get(tool, 0) + 1

        if tool == "rag_answer":
            res = run_rag(ctx, args, run_id)
        else:
            res = call_tool(ctx, tool, args, run_id=run_id)

        step_no = len(state["steps"]) + 1
        state["raw"][step_no] = res
        state["steps"].append({
            "step": step_no, "thought": decision.get("thought"), "planner": decision.get("planner"),
            "tool": tool, "args": args, "ok": res["ok"], "summary": summarize_observation(tool, res),
        })
        if res["ok"]:
            state["observations"][tool] = res["result"]
        else:
            err = res["error"]
            details = "; ".join(f"{d['field']}: {d['message']}" for d in err.get("details", []))
            message = friendly_error(err["message"]) if err["code"] == "LLM_ERROR" else err["message"]
            state["errors"].append({"tool": tool, "code": err["code"],
                                    "message": f"{message} ({details})" if details else message})

    final = finalize(ctx, state)
    tools_used = list(dict.fromkeys(s["tool"] for s in state["steps"] if s.get("tool")))
    if state["errors"] and status == "completed":
        status = "completed_with_errors"
    duration_ms = int((time.perf_counter() - start) * 1000)
    save_run(ctx.conn, run_id, request, rtype, status, state["steps"], tools_used, final["answer"], duration_ms)

    return {
        "run_id": run_id,
        "type": rtype,
        "classified_by": analysis["classified_by"],
        "draft": draft,
        "draft_by": draft_by,
        "status": status,
        **final,
        "tools_used": tools_used,
        "errors": state["errors"],
        "steps": state["steps"],
    }
