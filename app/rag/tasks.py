# (BackgroundTasks 2단계) 응답이 나간 뒤에 실행할 함수
#
# [먼저 알아 둘 것] 왜 store.py의 sync_post_embeddings를 바로 예약하지 않고, 함수를 하나 더 만드나?
#
#   요청 하나의 순서:
#     get_db()가 세션을 열어 줌 → 라우터 실행 → 응답 전송 → get_db()의 finally: db.close() → 예약한 작업 실행
#                                                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#   예약한 작업이 실행될 때는 요청에 쓰던 세션이 이미 닫혀 있어요.
#   그래서 이 함수는 db를 인자로 받지 않고, 스스로 새 세션을 열어요.
#
# [BG 힌트 2-1] 시그니처: def index_post(post_id: int) -> None:
#   인자는 post_id 하나뿐이에요. (db를 받지 않아요)
#
# [BG 힌트 2-2] 새 세션 열기
#   app/db.py의 SessionLocal을 import 해서 with SessionLocal() as db: 로 여세요.
#   with 블록이 끝나면 세션이 자동으로 닫혀요. (get_db의 try/finally와 같은 역할)
#   그 안에서 sync_post_embeddings(db, post_id)를 부르면 돼요.
#
# [BG 힌트 2-3] 예외를 꼭 잡으세요
#   Gemini가 429를 돌려주면 gemini_post가 HTTPException을 던져요.
#   하지만 응답은 이미 나갔기 때문에, 이 예외는 사용자에게 가지 않고 서버 로그에 traceback만 남아요.
#   try / except Exception as e: 로 감싸고, "어떤 글이" 실패했는지 남겨 두세요.
#     예) print(f"[index_post] post_id={post_id} 임베딩 실패: {e}")
#   실패한 글은 나중에 python -m scripts.build_rag_index 로 다시 채우면 돼요.
#
# [BG 힌트 2-4] (선택) 성공했을 때도 몇 개를 임베딩했는지 print 해 두면, 서버 로그로 동작을 확인하기 좋아요.
#   sync_post_embeddings가 돌려주는 int를 쓰면 돼요.
#
# [확인]
#   python -c "from app.rag.tasks import index_post; index_post(32)"
#   에러 없이 끝나면 돼요. 일부러 없는 id(예: 99999)도 넣어 보세요.
