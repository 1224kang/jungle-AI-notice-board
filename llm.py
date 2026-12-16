"""Gemini 호출 모듈 (Day 2).

다른 코드(RAG·MCP·Agent)는 Gemini SDK를 직접 만지지 않고 이 파일의 두 함수만 쓴다.
- generate(prompt, system=None)  -> str           : 텍스트 생성
- embed(texts, task_type=...)    -> list[list[float]] : 임베딩 벡터

실패는 전부 LLMError 하나로 바꿔서 올린다. 부르는 쪽은 except LLMError 하나만 잡고
e.kind("no_key", "rate_limit", "timeout", "api", "empty")로 경우를 나누면 된다.

설정은 리포 루트의 .env에서 읽는다.
    GEMINI_API_KEY=...            (필수)
    GEMINI_MODEL=...              (선택, 생성 모델 바꿀 때)
    GEMINI_EMBED_MODEL=...        (선택)

직접 실행하면 간단한 호출 확인을 한다:  python llm.py
"""
import json
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

BASE_DIR = Path(__file__).resolve().parent

# app.py를 어느 폴더에서 실행하든 리포 루트의 .env를 읽도록 경로를 명시한다.
# 이미 환경변수로 키가 잡혀 있으면 그쪽을 우선한다(override=False가 기본값).
load_dotenv(BASE_DIR / ".env")

# 모델 ID. 바뀌기 쉬운 값이라 .env로 덮어쓸 수 있게 했다.
GEN_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

# gemini-embedding-001의 기본 출력은 3072차원이다. 게시글 30여 개 규모에선 768이면 충분하고
# 저장·비교 비용이 1/4로 준다. 3072가 아닌 크기로 자르면 길이가 1이 아니게 되므로 직접 정규화한다.
EMBED_DIM = 768

TIMEOUT_MS = 30_000      # 요청 하나를 기다리는 최대 시간(밀리초). SDK가 ms 단위를 쓴다.
# 한 번의 embed 요청에 넣을 문장 수. API 상한은 100이지만, 무료 티어는 요청 수가 아니라 문장 수로 분당 100개를 센다.
# 100개씩 보내면 같은 1분 안에 다른 호출이 하나만 있어도 통째로 429가 나서 절반으로 둔다.
EMBED_BATCH_SIZE = 50


class LLMError(Exception):
    """Gemini 호출 실패를 한 종류로 묶은 예외.

    kind  : 실패 종류. 부르는 쪽이 분기할 때 쓴다.
    message: 사용자에게 그대로 보여줘도 되는 한국어 설명(키 값은 절대 넣지 않는다).
    """

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind
        self.message = message


# ---------- 네트워크 예외 모으기 ----------
# SDK는 HTTP 통신을 httpx(구버전) 또는 그 포크인 httpx2(신버전)로 한다.
# 타임아웃·연결 실패는 SDK가 감싸주지 않고 이 라이브러리 예외가 그대로 올라오므로,
# 설치된 쪽의 예외 클래스를 모아서 잡는다. 둘은 이름만 같고 서로 다른 클래스라 둘 다 필요하다.
_TIMEOUT_ERRORS = ()
_NETWORK_ERRORS = ()
for _name in ("httpx", "httpx2"):
    try:
        _mod = __import__(_name)
    except ImportError:
        continue
    _TIMEOUT_ERRORS += (_mod.TimeoutException,)
    _NETWORK_ERRORS += (_mod.HTTPError,)


# ---------- 클라이언트 ----------

_client = None


def get_client():
    """Client를 처음 필요할 때 한 번만 만든다(지연 생성).

    import 시점에 만들면 키가 없을 때 app.py 자체가 안 뜬다.
    게시판 기본 기능은 AI 없이도 돌아가야 하므로 실제 호출 때까지 미룬다.
    """
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise LLMError("no_key", ".env에 GEMINI_API_KEY가 없어.")
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        )
    return _client


def _call(fn):
    """SDK 호출을 실행하고, 나는 예외를 LLMError로 바꾼다.

    generate/embed가 같은 에러 처리를 공유하도록 한 곳에 모았다.
    자동 재시도는 하지 않는다. 무료 티어에서 429가 나면 몇 초 안에 다시 보내도 대개 또 막히고,
    Flask 요청이 그동안 멈춰 있게 되므로 실패를 바로 알리는 쪽을 택했다.
    """
    try:
        return fn()
    except errors.APIError as e:
        # 4xx/5xx 응답. e.code가 HTTP 상태 코드다.
        if e.code == 429:
            # 무료 티어의 분당/일일 요청 한도를 넘었을 때. 잠깐 뒤에 다시 하면 풀린다.
            raise LLMError("rate_limit", "Gemini 사용 한도를 넘었어. 잠시 후 다시 시도해 줘.") from e
        # 키가 틀리면 401/403이 아니라 400(API_KEY_INVALID)이 오기도 해서 메시지로도 확인한다.
        if e.code in (401, 403) or "API key" in (e.message or ""):
            raise LLMError("api", "API 키가 잘못됐거나 권한이 없어.") from e
        if e.code == 404:
            raise LLMError("api", "모델 ID를 찾을 수 없어. GEMINI_MODEL 값을 확인해 줘.") from e
        if e.code is not None and e.code >= 500:
            raise LLMError("api", "Gemini 서버 오류야. 잠시 후 다시 시도해 줘.") from e
        raise LLMError("api", f"Gemini 요청 실패 ({e.code}): {e.message}") from e
    except _TIMEOUT_ERRORS as e:
        raise LLMError("timeout", f"Gemini 응답이 {TIMEOUT_MS // 1000}초 안에 오지 않았어.") from e
    except _NETWORK_ERRORS as e:
        # 네트워크 끊김, DNS 실패 같은 연결 문제
        raise LLMError("api", "Gemini 서버에 연결하지 못했어.") from e


# ---------- 텍스트 생성 ----------

def generate(prompt, system=None, temperature=0.3):
    """프롬프트를 보내고 답변 텍스트를 돌려준다.

    system: 역할·규칙 같은 시스템 지시문. RAG에서 "근거가 없으면 모른다고 답해" 같은 규칙을 넣는다.
    temperature: 낮을수록 답이 일정하다. 게시판 도우미는 사실 위주라 낮게 둔다.
    """
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
    )
    response = _call(lambda: get_client().models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=config,
    ))

    # 안전 필터에 걸리거나 하면 예외 없이 text가 비어서 온다. 빈 문자열을 정상 답으로 넘기지 않는다.
    text = response.text
    if not text or not text.strip():
        raise LLMError("empty", "Gemini가 빈 답변을 돌려줬어.")
    return text.strip()


# ---------- 임베딩 ----------

def _normalize(vector):
    """벡터 길이를 1로 맞춘다. 그러면 코사인 유사도 = 내적이 되어 비교가 단순해진다."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        return vector
    return [x / norm for x in vector]


def embed(texts, task_type="RETRIEVAL_DOCUMENT"):
    """문자열 리스트를 임베딩 벡터 리스트로 바꾼다. 입력 순서 = 출력 순서.

    task_type:
      - "RETRIEVAL_DOCUMENT": 검색 대상 문서(게시글 chunk)를 저장할 때
      - "RETRIEVAL_QUERY"   : 사용자의 질문을 검색어로 쓸 때
    같은 모델이라도 문서/질문 용도를 알려주면 검색 정확도가 더 좋아진다.

    문자열 하나만 넘겨도 되고, 그때도 결과는 [벡터] 형태의 리스트다.
    """
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return []

    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=EMBED_DIM,
    )

    vectors = []
    # 한 요청에 넣을 수 있는 개수에 상한이 있어서 나눠 보낸다.
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        response = _call(lambda: get_client().models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=config,
        ))
        for item in response.embeddings:
            vectors.append(_normalize(item.values))

    if len(vectors) != len(texts):
        raise LLMError("empty", "임베딩 개수가 입력 개수와 달라.")
    return vectors


# ---------- Day 5: Agent용 (JSON 생성, tool 호출 대화) ----------
#
# 왜 generate()와 따로 두나
#   generate()는 "문자열 하나 넣고 문자열 하나 받기"다. Agent는 두 가지가 더 필요하다.
#     1) 정해진 모양의 JSON(분류 결과, 점검 결과)을 확실히 받기 → generate_json
#     2) "이 tool을 이 인자로 불러 줘"라는 요청(function call)을 받고, 결과를 돌려주며 대화를 이어 가기 → chat_step
#   Gemini 전용 타입(types.Content, Part …)은 이 파일 안에서만 쓰고,
#   agent.py에는 평범한 dict/list만 오가게 한다. 그래야 agent.py 테스트에서 가짜로 바꿔 끼우기 쉽다.
#
# 대화 기록(history)
#   chat_step에 넘기는 history는 "지금까지 오간 메시지" 리스트다. 순서가 곧 대화 흐름이다.
#     [user_message("질문"),              ← 사용자
#      turn.raw,                          ← 모델: "search_posts(query=...) 불러 줘"
#      tool_results_message([...]),       ← 우리: tool 결과
#      turn.raw, ...]                     ← 모델: 최종 답
#   모델 턴(turn.raw)은 받은 그대로 다시 넣어야 한다. Gemini 3 계열은 function call에 thought_signature
#   (모델이 왜 그 호출을 했는지에 대한 암호화된 메모)를 붙여 보내는데, 다음 요청에 그걸 같이 돌려보내지 않으면
#   거부하거나 맥락을 잃는다. 그래서 내용을 새로 조립하지 않고 원본 객체를 그대로 보관한다.


class ToolTurn:
    """chat_step 한 번의 결과.

    calls: 모델이 요청한 tool 호출들 [{"id", "name", "args"}]. 비어 있으면 모델이 답을 끝낸 것.
    text : 모델이 쓴 글(최종 답). tool을 요청하는 턴에서는 보통 None.
    raw  : history에 그대로 다시 넣을 모델 턴 원본(위 설명 참고).
    """

    def __init__(self, calls, text, raw):
        self.calls = calls
        self.text = text
        self.raw = raw


def user_message(text):
    """history에 넣을 사용자 메시지."""
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def tool_results_message(results):
    """tool 실행 결과들을 history에 넣을 메시지 하나로 만든다.

    results: [{"id", "name", "response"(dict)}]. 모델이 한 턴에 여러 tool을 요청했으면 결과도 한 메시지에 모아 보낸다.
    id를 같이 넣는 이유: 같은 tool을 한 턴에 두 번 요청했을 때(get_post 6번, 24번) 어느 결과가 어느 요청 것인지 짝을 맞추려고.
    """
    parts = [
        types.Part(function_response=types.FunctionResponse(id=r.get("id"), name=r["name"], response=r["response"]))
        for r in results
    ]
    return types.Content(role="user", parts=parts)


def _declarations(tools):
    """[{"name", "description", "parameters"(JSON 스키마)}] → Gemini FunctionDeclaration 리스트.

    MCP 서버의 list_tools가 주는 입력 스키마(JSON Schema)를 그대로 넘긴다(parameters_json_schema).
    tool 설명·인자 모양을 MCP 서버 한 곳에서만 관리하고 여기서는 번역만 한다.
    """
    return [
        types.FunctionDeclaration(name=t["name"], description=t.get("description") or "",
                                  parameters_json_schema=t["parameters"])
        for t in tools
    ]


def chat_step(history, system=None, tools=(), mode="AUTO", response_schema=None, temperature=0.2):
    """history를 보내고 모델의 다음 턴 하나를 받는다. tool을 실제로 실행하지는 않는다(그건 agent.py 몫).

    mode    : "AUTO" 모델이 tool을 부를지 말지 고름 / "ANY" 반드시 tool을 부름 / "NONE" tool을 못 부름(답만)
    tools   : 이번 대화에서 모델에게 보여 줄 tool 목록. agent.py가 요청 유형에 맞는 tool만 골라서 넘긴다.
              모델은 목록에 없는 tool은 존재 자체를 모르니 부를 수 없다.
    response_schema: 주면 최종 답(text)을 이 JSON 스키마 모양으로 받는다(점검 결과처럼 화면이 칸별로 쓰는 답).

    SDK의 "자동 함수 호출"은 끈다. 켜 두면 SDK가 tool을 알아서 실행하고 반복까지 해 버려서
    최대 반복·중복 호출 방지·로그 같은 Agent 규칙을 우리가 끼워 넣을 자리가 없어진다.
    """
    function_config = types.FunctionCallingConfig(mode=mode)
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    if tools:
        config.tools = [types.Tool(function_declarations=_declarations(tools))]
        config.tool_config = types.ToolConfig(function_calling_config=function_config)
    if response_schema is not None:
        config.response_mime_type = "application/json"
        config.response_json_schema = response_schema

    response = _call(lambda: get_client().models.generate_content(
        model=GEN_MODEL, contents=list(history), config=config))

    if not response.candidates or response.candidates[0].content is None:
        raise LLMError("empty", "Gemini가 빈 답변을 돌려줬어.")
    raw = response.candidates[0].content
    calls = [{"id": fc.id, "name": fc.name, "args": dict(fc.args or {})} for fc in (response.function_calls or [])]
    # response.text는 function call만 있는 턴에서 None이다. 글 부분만 모아 쓴다.
    text = "".join(p.text for p in (raw.parts or []) if p.text and not p.thought).strip() or None
    if not calls and not text:
        raise LLMError("empty", "Gemini가 빈 답변을 돌려줬어.")
    return ToolTurn(calls, text, raw)


def parse_json(text):
    """모델이 준 JSON 문자열 → dict. 가끔 ```json … ``` 로 감싸 오는 경우도 받아 준다."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        value = json.loads(text)
    except ValueError as e:
        raise LLMError("empty", "Gemini가 약속한 JSON 형식으로 답하지 않았어.") from e
    if not isinstance(value, dict):
        raise LLMError("empty", "Gemini가 약속한 JSON 형식으로 답하지 않았어.")
    return value


def generate_json(prompt, schema, system=None, temperature=0):
    """프롬프트 → schema 모양의 dict. 분류처럼 "정해진 칸에 정해진 값"이 필요할 때 쓴다.

    response_json_schema를 주면 Gemini가 그 모양을 지키도록 출력 자체를 제한한다(structured output).
    "JSON으로 답해 줘"라고 프롬프트로만 부탁하는 것보다 훨씬 확실하다. 그래도 파싱은 방어적으로 한다.
    """
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        response_mime_type="application/json",
        response_json_schema=schema,
    )
    response = _call(lambda: get_client().models.generate_content(
        model=GEN_MODEL, contents=prompt, config=config))
    if not response.text:
        raise LLMError("empty", "Gemini가 빈 답변을 돌려줬어.")
    return parse_json(response.text)


# ---------- 직접 실행 시 호출 확인 ----------

if __name__ == "__main__":
    print(f"생성 모델: {GEN_MODEL} / 임베딩 모델: {EMBED_MODEL} ({EMBED_DIM}차원)")
    try:
        answer = generate("한 문장으로 답해: 운영체제에서 페이지 폴트란?")
        print("[generate]", answer)

        doc_vec = embed("fork 후 printf가 두 번 찍히는 이유", "RETRIEVAL_DOCUMENT")[0]
        query_vec = embed("printf 출력이 중복돼요", "RETRIEVAL_QUERY")[0]
        similarity = sum(a * b for a, b in zip(doc_vec, query_vec))  # 정규화했으니 내적 = 코사인 유사도
        print(f"[embed] 길이 {len(doc_vec)}, 문서-질문 유사도 {similarity:.3f}")
    except LLMError as e:
        print(f"[실패] {e.kind}: {e.message}")
