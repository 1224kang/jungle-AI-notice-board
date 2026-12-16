import os
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

with patch.dict(os.environ, DATABASE_URL="postgresql+psycopg://localhost/test", GEMINI_API_KEY=""):
    from app.rag import rewrite, store
    from app.rag.chunk import RagChunk, document_to_chunks, group_comments, split_text
    from app.rag.generate import GeneratedAnswer
    from app.rag.search import search
    from app.schemas.rag import RagDocument, RagQuestion
    from app.services import rag_service as service
    from app.tools import board


def chunk(post_id, n=0, text="본문"):
    return RagChunk(post_id, f"글 {post_id}", text, n)


class RagTests(unittest.TestCase):
    def test_section_headers_and_overlap(self):
        text = "가" * 350 + "\n\n" + "나" * 300
        self.assertEqual(split_text(text), ["가" * 350, "가" * 98 + "\n\n" + "나" * 300])
        with self.assertRaises(ValueError):
            split_text("문장", 5, 5)
        doc = RagDocument(post_id=1, title="게시판", tags=["RAG"], text=text, comments=["댓글 내용"])
        chunks = document_to_chunks(doc)
        self.assertEqual([c.is_comment for c in chunks], [False, False, True])
        self.assertTrue(all("제목: 게시판\n태그: RAG" in c.chunk for c in chunks))
        self.assertNotIn("댓글 내용", chunks[1].chunk)

    def test_short_comments(self):
        answer = "이 내용은 독립적인 근거가 될 수 있는 충분히 긴 댓글입니다."
        self.assertEqual(group_comments(["질문", answer, "감사", answer]), ["질문\n" + answer + "\n감사", answer])
        self.assertEqual(group_comments(["", "짧은 답"]), ["짧은 답"])

    def test_fill_top_k_after_per_post_cap(self):
        index = [(chunk(1, i), [1.0]) for i in range(8)]
        index.extend((chunk(i), [0.6]) for i in (2, 3, 4))
        self.assertEqual([c.post_id for _, c in search([1], index)], [1, 1, 2, 3, 4])

    def test_query_union_uses_max_and_keeps_original(self):
        index = [(chunk(1), [1, 0]), (chunk(2), [0, 1]), (chunk(3), [0.4, 0.4])]
        hits = search([1, 0], index, rewritten_vector=[0, 1])
        self.assertEqual([c.post_id for _, c in hits], [1, 2])

    def test_duplicate_detection_excludes_comments(self):
        index = [(chunk(1, 1, "댓글:\n정답"), [1]), (chunk(2), [0.9])]
        with (patch.object(board, "SessionLocal"), patch.object(board, "load_index", return_value=index),
              patch.object(board, "embed_text", return_value=[1])):
            result = board.detect_duplicate("질문", "본문")
        self.assertEqual([p["id"] for p in result["posts"]], [2])

    def test_threshold_hit_skips_rewrite(self):
        with (patch.object(rewrite.settings, "rag_query_rewrite", True),
              patch.object(rewrite, "rewrite_query") as expand,
              patch.object(rewrite, "embed_query", return_value=[1]) as embed):
            self.assertEqual(rewrite.search_question("질문", []), [])
            hits = rewrite.search_question("질문", [(chunk(1), [0.55])])
            self.assertEqual(hits, [(0.55, chunk(1))])
            embed.assert_called_once_with("질문")
            expand.assert_not_called()

    def test_miss_rewrites_once_and_respects_tool_limit(self):
        index = [(chunk(1, 0), [0.1, 0.9]), (chunk(1, 1), [0.2, 0.8])]
        reply = {"candidates": [{"content": {"parts": [{"text": "lazy loading"}]}}]}
        with (patch.object(rewrite.settings, "rag_query_rewrite", True),
              patch.object(rewrite, "gemini_post", return_value=reply) as api,
              patch.object(rewrite, "embed_query", side_effect=[[1, 0], [0, 1]]) as embed):
            hits = rewrite.search_question("레이지로드", index, max_per_post=1)
            self.assertEqual(hits, [(0.9, chunk(1))])
            self.assertEqual([c.args[0] for c in embed.call_args_list], ["레이지로드", "lazy loading"])
            api.assert_called_once()

    def test_second_miss_stops(self):
        with (patch.object(rewrite.settings, "rag_query_rewrite", True),
              patch.object(rewrite, "rewrite_query", return_value="확장") as expand,
              patch.object(rewrite, "embed_query", return_value=[1]) as embed):
            self.assertEqual(rewrite.search_question("질문", [(chunk(1), [0.1])]), [])
            self.assertEqual(embed.call_count, 2)
            expand.assert_called_once_with("질문")

    def test_rewrite_failure_and_disabled_setting(self):
        with (patch.object(rewrite, "gemini_post", side_effect=HTTPException(503)) as api,
              patch.object(rewrite, "embed_query", return_value=[1]) as embed):
            for enabled in (False, True):
                with patch.object(rewrite.settings, "rag_query_rewrite", enabled):
                    self.assertEqual(rewrite.search_question("질문", [(chunk(1), [0.1])]), [])
            api.assert_called_once()
            self.assertEqual(embed.call_count, 2)

    def test_index_model_change(self):
        original = store.text_hash(chunk(1))
        with patch.object(store, "EMBEDDING_MODEL", "changed"):
            self.assertNotEqual(original, store.text_hash(chunk(1)))
        with patch.object(store, "EMBEDDING_DIMENSION", 2):
            self.assertNotEqual(original, store.text_hash(chunk(1)))

    def ask(self, score, answerable, ids):
        generated = GeneratedAnswer(answerable=answerable, answer="응답", source_ids=ids)
        with (patch.object(service, "sync_chunk_embeddings"),
              patch.object(service, "load_index", return_value=[(chunk(1), [score])]),
              patch.object(rewrite, "embed_query", return_value=[1]),
              patch.object(rewrite.settings, "rag_query_rewrite", False),
              patch.object(service, "generate_answer", return_value=generated) as generate):
            result = service.RagService(Mock()).ask_rag(RagQuestion(question="질문"))
            return result, generate

    def test_no_generation_below_threshold(self):
        result, generate = self.ask(0.1, True, [1])
        generate.assert_not_called()
        self.assertEqual(result.sources, [])

    def test_refuse_without_valid_evidence(self):
        for answerable, ids in [(False, [1]), (True, [999]), (True, [])]:
            result, _ = self.ask(1, answerable, ids)
            self.assertEqual((result.answer, result.sources), (service.NOT_FOUND, []))

    def test_filter_and_deduplicate_sources(self):
        result, _ = self.ask(1, True, [1, 1, 999])
        self.assertEqual([s.id for s in result.sources], [1])
