# Agent 5단계: 실행 로그 저장
#
# 에이전트를 한 번 실행할 때마다 logs/agent.jsonl에 JSON 한 줄을 덧붙여요 (JSONL: 한 줄 = 실행 한 번).
#   {"time": "2026-12-16T15:02:11", "message": "요즘 댓글에서 논쟁이 ...", "request_type": "moderation",
#    "reason": "...", "steps": [{"step": 1, "tool": "get_active_posts", "status": "ok", ...}],
#    "tools_used": ["get_active_posts"], "rounds": 2, "hit_max_steps": false,
#    "answer": "...", "error": null, "duration_ms": 5321}
#
# 테이블이 아니라 파일인 이유: 지금은 남겨 두기만 하면 돼서요. 화면에서 기록을 다시 보여 줘야 할 때 테이블로 옮겨요.
# 읽을 때: 줄마다 json.loads 하면 돼요. 터미널에서는 tail -n 1 logs/agent.jsonl | python -m json.tool

import json
import threading
from pathlib import Path

# app/agent/log.py → 프로젝트 루트/logs/agent.jsonl (어느 폴더에서 실행해도 같은 곳)
LOG_PATH = Path(__file__).resolve().parents[2] / "logs" / "agent.jsonl"

# FastAPI는 요청 여러 개를 동시에 처리할 수 있어요. 두 요청이 같은 파일에 동시에 쓰면
# 줄이 섞일 수 있어서, 한 번에 하나만 쓰게 잠가요.
_lock = threading.Lock()


def save_run(record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, default=str)  # default=str: datetime 같은 값도 문자열로
    try:
        with _lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
    except OSError as error:
        # 로그를 못 남겼다고 사용자 답변까지 실패하면 안 돼요. 서버 로그에만 남겨요
        print(f"[agent log] 저장 실패: {error}")
