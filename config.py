import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATABASE_PATH = os.getenv("DATABASE_PATH", str(BASE_DIR / "instance" / "board.db"))

# Day 2: LLM / 임베딩 (Gemini 무료 등급)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# RAG chunk 설정 (글자 수 기준). 근거: seed 문서 중간값 324자 → 대부분 1 chunk, 긴 회고글만 분할
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# Day 3: RAG 검색. MIN_SCORE 근거: 실제 Gemini 점수에서 관련 글 0.71~0.81, 잡음 0.62~0.67 (러닝로그 Day 3)
# TOP_K는 chunk 수. 개선 2에서 게시글당 chunk 2개까지 허용하면서 3 → 4 (한 글이 2자리를 써도 다른 글 2개가 들어올 자리)
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
RAG_MAX_CHUNKS_PER_POST = int(os.getenv("RAG_MAX_CHUNKS_PER_POST", "2"))
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.70"))

# Day 4: detect_duplicate tool. 후보는 RAG_MIN_SCORE 이상, 그중 최고점이 HIGH 이상이면 "중복 가능성 높음"
# 0.85는 임시값. 실제 Gemini 점수를 찍어 보고 Day 3처럼 다시 정한다
DUPLICATE_TOP_K = int(os.getenv("DUPLICATE_TOP_K", "3"))
DUPLICATE_HIGH_SCORE = float(os.getenv("DUPLICATE_HIGH_SCORE", "0.85"))

# Day 5: Agent
AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "5"))  # tool 실행 최대 횟수 (무한 루프 방지)

# Day 5: suggest_tags 후보 태그
TAG_SIMILAR_POSTS = int(os.getenv("TAG_SIMILAR_POSTS", "5"))  # 태그를 가져올 비슷한 글 수
TAG_POPULAR_LIMIT = int(os.getenv("TAG_POPULAR_LIMIT", "15"))  # 함께 보여 줄 인기 태그 수
