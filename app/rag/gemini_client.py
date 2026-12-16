# Gemini API에 POST 요청을 보내는 공통 함수
#
# 임베딩(embedding/embedding.py)과 답변 생성(generate.py)이 둘 다 Gemini를 부르니까,
# 요청 보내는 부분만 여기로 빼서 같이 써요. (원래 embedding.py 1단계에 있던 _post예요)

import json
import time
import urllib.error
import urllib.request

from fastapi import HTTPException

from app.config import settings

API_BASE = "https://generativelanguage.googleapis.com/v1beta/"

RETRIES_ON_503 = 1
RETRY_WAIT_SECONDS = 2


# path 예시: "models/gemini-embedding-2:embedContent"
# body 예시: {"content": {"parts": [{"text": "안녕"}]}}
#
# [힌트 1-1] 요청 만들기: urllib.request.Request(주소, data=..., headers=..., method="POST")
#   - 주소: API_BASE + path
#   - data: body(dict)를 JSON 문자열로 바꾼 뒤 bytes로 → json.dumps(body).encode("utf-8")
#   - headers: 두 개가 필요해요
#       "Content-Type": "application/json"
#       "x-goog-api-key": API 키
#
# [힌트 1-2] 보내고 받기: urllib.request.urlopen(요청, timeout=...)
#   with 문으로 열고, 응답을 json.load(응답)으로 읽으면 dict가 나와요.
#
# [힌트 1-3] 실패하면 urllib.error.HTTPError가 나요.
#   (400이면 body 모양이 틀림, 403이면 키 문제, 429면 사용량 초과)
#   FastAPI의 HTTPException으로 바꿔서 던지면, 라우터까지 올라가서 프론트에 {"detail": 메시지}로 전달돼요.
#   assistant.js는 응답이 실패면 result.detail을 화면에 보여 줘요.
def gemini_post(path: str, body: dict, timeout: float = 30) -> dict:
    api_key = settings.gemini_api_key.get_secret_value().strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="AI 기능을 사용하려면 GEMINI_API_KEY를 설정해 주세요.")

    request = urllib.request.Request(
        API_BASE + path,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    # 503은 Gemini 서버가 잠깐 바쁘다는 뜻이라, 조금 기다렸다가 한 번만 다시 보내요.
    #   에이전트는 요청 하나에 Gemini를 여러 번 불러서, 한 번의 503으로 전체가 실패하는 일이 잦았어요.
    #   429(사용량 초과)는 1분은 기다려야 풀려서 여기서 재시도하지 않아요.
    for attempt in range(RETRIES_ON_503 + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 503 and attempt < RETRIES_ON_503:
                time.sleep(RETRY_WAIT_SECONDS)
                continue
            # 429: 사용량 초과. 잠깐 기다리면 다시 되니까 다른 에러와 구분해서 알려 줘요.
            if error.code == 429:
                raise HTTPException(
                    status_code=429,
                    detail="Gemini 사용량 한도에 도달했어요. 1분 정도 뒤에 다시 시도해 주세요.",
                ) from None
            raise HTTPException(status_code=502, detail=f"Gemini 요청이 실패했어요. (HTTP {error.code})") from None
        except (urllib.error.URLError, TimeoutError):
            # 인터넷 연결 문제나 응답이 너무 늦을 때
            raise HTTPException(status_code=502, detail="Gemini 서버에 연결하지 못했어요.") from None
    raise AssertionError("반복문 안에서 return 하거나 raise 해서 여기는 오지 않아요")
