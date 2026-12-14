"""사이드바 게시판 라디오: 채널 3개의 송출 목록을 만든다.

채널
  88.1 답변대기  댓글이 하나도 없는 질문(최신순). 답해 줄 사람을 부르는 용도
  91.5 새 답변   최근 달린 댓글 미리보기(최신순)
  95.7 AI 브리핑 저장된 AI 요약(summary_cache)의 "답변:" 줄

왜 AI 브리핑은 저장된 요약만 쓰나
  라디오는 목록·상세 화면을 열 때마다 그려진다. 여기서 요약이 없는 글마다 Gemini를 부르면
  화면 하나 여는 데 요청이 여러 번 나가서 무료 티어 한도를 금방 다 쓴다.
  그래서 "누군가 AI 요약 버튼(또는 MCP summarize_thread)으로 이미 만든 요약"만 송출한다.
  글이 바뀌어 지문(doc_hash)이 달라진 요약은 내용이 낡았을 수 있어서 뺀다.

데이터는 화면을 그릴 때 템플릿에 JSON으로 같이 넣고(_sidebar.html), 채널 전환·넘김은 static/radio.js가 한다.
API를 따로 두지 않은 이유: 목록 몇 줄이라 페이지와 같이 보내는 게 요청 한 번을 아낀다.
"""
import db
import rag

ITEMS_PER_CHANNEL = 8
PREVIEW_CHARS = 40


def _clip(text, limit=PREVIEW_CHARS):
    text = " ".join(text.split())  # 줄바꿈을 한 칸으로(한 줄 송출이라)
    return text if len(text) <= limit else text[:limit] + "…"


def open_posts(conn, limit=ITEMS_PER_CHANNEL):
    """88.1 답변대기. 공지는 답을 기다리는 질문이 아니라 뺀다."""
    rows = conn.execute(
        "SELECT p.id, p.title, p.author, p.created_at FROM posts p"
        " WHERE NOT EXISTS (SELECT 1 FROM comments c WHERE c.post_id = p.id)"
        "   AND NOT EXISTS (SELECT 1 FROM post_tags t WHERE t.post_id = p.id AND t.tag = ?)"
        " ORDER BY p.created_at DESC, p.id DESC LIMIT ?",
        (db.NOTICE_TAG, limit),
    ).fetchall()
    return [{"id": r["id"], "text": r["title"],
             "sub": f"{r['author']} · {r['created_at'][:10].replace('-', '.')} · 아직 답변 없음"} for r in rows]


def recent_comments(conn, limit=ITEMS_PER_CHANNEL):
    """91.5 새 답변. 댓글 id가 클수록 나중에 달린 것."""
    rows = conn.execute(
        "SELECT c.author, c.body, p.id, p.title FROM comments c JOIN posts p ON p.id = c.post_id"
        " ORDER BY c.id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [{"id": r["id"], "text": f"{r['author']}: {_clip(r['body'])}",
             "sub": f"#{r['id']:03d} {_clip(r['title'], 28)}"} for r in rows]


def _answer_line(summary):
    """요약 세 줄(질문/답변/남은 문제) 중 "답변:" 줄. 형식이 다르면 첫 줄."""
    lines = [l.strip() for l in summary.splitlines() if l.strip()]
    for line in lines:
        if line.startswith("답변:"):
            return line.removeprefix("답변:").strip()
    return lines[0] if lines else ""


def briefings(conn, limit=ITEMS_PER_CHANNEL):
    """95.7 AI 브리핑. 저장된 요약 중 지금 글과 지문이 같은 것만. Gemini는 부르지 않는다."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'summary_cache'").fetchone()
    if not exists:  # 아직 아무도 요약을 안 만들었으면 테이블 자체가 없다
        return []
    items = []
    for row in conn.execute("SELECT post_id, doc_hash, summary FROM summary_cache ORDER BY post_id DESC"):
        post = db.get_post(row["post_id"], conn=conn)
        if post is None or rag.doc_hash(post) != row["doc_hash"]:
            continue  # 지워졌거나 요약 뒤에 글·댓글이 바뀜
        line = _answer_line(row["summary"])
        if not line:
            continue
        items.append({"id": post["id"], "text": line,
                      "sub": f"#{post['id']:03d} {_clip(post['title'], 22)} · 답변 {post['comment_count']}개 기준"})
        if len(items) >= limit:
            break
    return items


def channels(conn):
    """템플릿에 넣을 채널 목록. empty는 송출할 게 없을 때 보여 줄 문구."""
    return [
        {"freq": "88.1", "name": "답변대기", "items": open_posts(conn),
         "empty": "답변을 기다리는 질문이 없어"},
        {"freq": "91.5", "name": "새 답변", "items": recent_comments(conn),
         "empty": "아직 달린 답변이 없어"},
        {"freq": "95.7", "name": "AI 브리핑", "items": briefings(conn),
         "empty": "저장된 AI 요약이 없어. 글 상세에서 AI 요약을 누르면 여기에 나와"},
    ]
