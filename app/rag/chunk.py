# 문서(RagDocument) -> 청크 여러 개
#
# [먼저 알아 둘 것] 지금 DB의 문서 길이
#   body와 댓글의 255자 제한을 없애고(Text 타입) 긴 게시글 4개를 추가했어요.
#   이제 35개 문서 중 대부분은 300자 이하이고, 긴 글 4개(id 32~35)는 850자 ~ 1450자예요.
#   짧은 글은 청크 1개, 긴 글은 여러 개로 잘려야 해요.
#   처음엔 CHUNK_SIZE를 작게(100) 잡아서 잘리는 모습을 눈으로 확인하고, 나중에 300~500으로 늘려 보세요.
#   긴 글 중 "16주차 ... 발표 일정 정리"(id 32)는 발표 장소·시간이 본문 뒷부분에 있어서,
#   청크가 잘 잘렸는지 검색으로 확인하기 좋아요.
#
# 단계는 3개예요. 한 번에 하나씩, 위에서부터 채우세요.
#   1단계: 청크 모양 정하기        (RagChunk)
#   2단계: 문자열 하나를 자르기    (split_text)       ← 핵심
#   3단계: 문서를 청크로 바꾸기    (document_to_chunks)

from dataclasses import dataclass

from app.schemas.rag import RagDocument

CHUNK_SIZE = 100     # 청크 하나의 최대 글자 수 (공부용으로 작게. 나중에 300~500 정도로)
CHUNK_OVERLAP = 20   # 앞 청크와 겹치게 둘 글자 수


# ──────────────────────────────────────────────
# 1단계: 청크 모양 정하기
# ──────────────────────────────────────────────
# [힌트 1-1] 청크도 RagDocument처럼 "어느 게시글에서 왔는지"를 알아야 해요.
#   나중에 검색 결과로 이 청크가 뽑히면, 출처(RagSource)에 post_id와 title을 넣어야 하니까요.
#   그래서 필드는 RagDocument와 거의 같아요: post_id, title, text
#
# [힌트 1-2] 하나만 더 생각해 보세요.
#   게시글 하나가 청크 3개로 잘렸을 때, 셋을 구분할 방법이 있으면 좋을까요?
#   (예: 몇 번째 조각인지 나타내는 숫자 필드)
#
# [힌트 1-3] 이건 API로 나가지 않고 코드 안에서만 쓰니까 @dataclass면 충분해요.
@dataclass(frozen=True)
class RagChunk:
    post_id: int
    title: str
    chunk: str
    chunk_num: int


# ──────────────────────────────────────────────
# 2단계: 문자열 하나를 자르기
# ──────────────────────────────────────────────
# 먼저 RagDocument는 잊고, "긴 문자열 → 짧은 문자열 리스트"만 생각하세요.
#
# [힌트 2-1] 겹침 없이 자르는 것부터 하세요. (CHUNK_OVERLAP은 일단 무시)
#   text[start:end] 슬라이싱으로 잘라요.
#   start = 0에서 시작해서, 한 조각 자를 때마다 start를 CHUNK_SIZE만큼 앞으로 옮기면 돼요.
#   예) 길이 250, CHUNK_SIZE 100
#       1바퀴: start=0   → text[0:100]
#       2바퀴: start=100 → text[100:200]
#       3바퀴: start=200 → text[200:300]  (끝을 넘어도 슬라이싱은 에러가 안 나요)
#       4바퀴: start=300 → 길이보다 크니까 멈춤
#
# [힌트 2-2] 그게 되면 겹침을 넣으세요.
#   다음 start를 CHUNK_SIZE가 아니라 (CHUNK_SIZE - CHUNK_OVERLAP)만큼만 옮기면 돼요.
#   예) 100 - 20 = 80씩 이동
#       1바퀴: text[0:100]
#       2바퀴: text[80:180]    ← 80~99가 1바퀴와 겹침
#   왜 겹치게 하나? 문장이 하필 경계에서 잘리면, 앞뒤 청크 어디에도 그 문장이 온전히 없게 돼요.
#
# [힌트 2-3] 무한 루프 조심
#   CHUNK_OVERLAP이 CHUNK_SIZE보다 크거나 같으면 start가 앞으로 안 가요.
#
# [힌트 2-4] 마지막 조각 확인
#   겹침을 넣으면, 이미 앞 조각에 전부 들어간 짧은 꼬리 조각이 하나 더 생길 수 있어요.
#   조각의 끝(end)이 이미 문자열 끝에 닿았으면 거기서 멈추면 돼요.
#
# [힌트 2-5] (여유 있으면) 단어 중간에서 안 잘리게 하기
#   자를 위치 근처의 공백이나 줄바꿈을 찾아서 거기서 자르면 더 자연스러워요. str.rfind()를 찾아보세요.
#   처음에는 건너뛰어도 돼요.
def split_text(text: str) -> list[str]:
    chunks=[]
    start=0
    while start < len(text):
        end=start+CHUNK_SIZE

        # start~end 사이에서 마지막 공백을 찾고 거기서 끊는다
        # [고침 1] 마지막 조각(end가 이미 끝에 닿거나 넘음)은 공백에서 자를 필요가 없으니 건너뛴다
        if end < len(text):
            # [고침 2] 찾는 범위는 조각의 뒤쪽 절반 (start + 50 ~ end). // 로 정수를 만든다
            space=text.rfind(" ", start + CHUNK_SIZE // 2, end)
            # [고침 3] 못 찾으면 -1이니까 직접 비교한다. 찾았으면 end만 그 위치로 바꾼다
            if space != -1:
                end=space
        chunk=text[start:end]
        chunks.append(chunk)

        if end >= len(text):
            return chunks

        # [고침 4] 다음 start는 "실제로 자른 end"에서 겹침만큼 뒤로
        start=end-CHUNK_OVERLAP
    return chunks


# ──────────────────────────────────────────────
# 3단계: 문서를 청크로 바꾸기
# ──────────────────────────────────────────────
# [힌트 3-1] split_text(document.text)로 문자열 조각들을 얻으세요.
#
# [힌트 3-2] 조각마다 RagChunk를 만드세요.
#   post_id, title은 document에서 그대로 가져오면 돼요.
#   몇 번째 조각인지 필요하면 enumerate()를 쓰세요.
#
# [힌트 3-3] 잘린 조각에도 제목을 붙일지 생각해 보세요.
#   문서 text는 "제목: ...\n작성자: ...\n본문: ..." 순서라서,
#   두 번째 조각부터는 제목이 없어요. 그 조각만 보고 무슨 글인지 알 수 있을까요?
#   조각 앞에 f"제목: {document.title}\n"을 붙이면 검색이 더 잘 될 수도 있어요.
def document_to_chunks(document: RagDocument) -> list[RagChunk]:
    chunks=split_text(document.text)
    chunk_list=[]
    for i,chunk in enumerate(chunks):
        chunk=chunks[i]
        chunk_list.append(RagChunk(post_id=document.post_id, title=document.title, chunk=chunk, chunk_num=i))

    return chunk_list


# [확인 방법]
#   2단계가 끝나면, 파이썬에서 이것만 따로 돌려 보세요 (DB 필요 없음):
#       from app.rag.chunk import split_text
#       for piece in split_text("가" * 250):
#           print(len(piece), piece[:5])
#   CHUNK_SIZE=100, CHUNK_OVERLAP=20이면 길이가 100, 100, 90 이렇게 나와야 해요.
#   (0~100, 80~180, 160~250)
#
#   3단계가 끝나면 scripts/check_documents.py에서
#   post_to_document 결과를 document_to_chunks에 넣고 print해 보세요.
