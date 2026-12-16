"""LLM 호출을 한 곳에 모아 둔 모듈. (구현 완료 - 직접 짤 부분 아님)

다른 코드는 ask_llm()만 부르게 해서, 나중에 Gemini → Ollama 등으로 바꿀 때 이 파일만 고치면 된다.

동작 확인:
    python -m services.llm "프로세스와 스레드 차이를 한 줄로 설명해줘"
"""
import sys
import time

import config


class LLMError(RuntimeError):
    """키 누락, 한도 초과, 네트워크 오류 등 LLM 호출 실패."""


# 잠깐 기다리면 풀리는 오류. 503 UNAVAILABLE(서버 혼잡), 429 RESOURCE_EXHAUSTED(분당 한도)
TRANSIENT_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded")
RETRY_DELAYS = (1.0, 3.0)  # 실패하면 1초, 3초 쉬고 다시 시도 (총 3번)


def is_transient(e: Exception) -> bool:
    return any(m in str(e) for m in TRANSIENT_MARKERS)


_client = None


def _get_client():
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise LLMError("GEMINI_API_KEY가 설정되지 않았습니다. .env를 확인하세요.")
        from google import genai

        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def ask_llm(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> str:
    """prompt(user 메시지)를 보내고 답변 텍스트를 돌려준다.

    - system: 역할·규칙·출력 형식 지침 (Day 3에서 "근거 밖 내용은 답하지 마" 같은 규칙을 넣을 곳)
    - temperature: 근거 기반 답변이라 낮게 기본값 0.2
    - max_tokens: 출력 토큰 상한 (무료 한도·답변 잘림 사이 균형)
    """
    from google.genai import types

    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            resp = _get_client().models.generate_content(
                model=config.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            break
        except LLMError:
            raise
        except Exception as e:  # SDK 예외 종류가 많아 한 번에 감싼다
            if is_transient(e) and attempt < len(RETRY_DELAYS):
                time.sleep(RETRY_DELAYS[attempt])
                continue
            raise LLMError(f"LLM 호출 실패: {e}") from e

    if not resp.text:
        raise LLMError("LLM이 빈 응답을 돌려줬습니다.")
    return resp.text


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "안녕? 한 문장으로 자기소개 해줘."
    print(ask_llm(question))
