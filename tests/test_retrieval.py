import io
import os
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from researchmate.cli import main
from researchmate.config import DEFAULT_EMBEDDING_MODEL, PARENT_CHILD_STRATEGY, Settings, load_settings
from researchmate.evaluation import capture, score
from researchmate.pdf import PdfChunk
from researchmate.retrieval import _chunk_metadata, index_pdf_chunks, make_pdf_tool, search_documents, search_pdf_index


class PdfSearchTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            None, None, DEFAULT_EMBEDDING_MODEL, None, Path("unused"),
            pdf_chunking_strategy="legacy", pdf_retrieval_mode="vector",
        )
        collection_patch = patch("researchmate.retrieval._open_collection")
        embedding_patch = patch("researchmate.retrieval._embedding_model")
        self.addCleanup(collection_patch.stop)
        self.addCleanup(embedding_patch.stop)
        self.collection = collection_patch.start().return_value
        self.embedding = embedding_patch.start()
        vector = SimpleNamespace(tolist=lambda: [0.0, 1.0])
        self.embedding.return_value.embed.side_effect = lambda _: iter([vector])
        self.collection.count.return_value = 2
        self.collection.query.return_value = {
            "documents": [["paper result", "unrelated result"]],
            "metadatas": [[
                {"document_id": "test", "title": "paper.pdf", "page": 2, "chunk_index": 1},
                {"document_id": "test", "title": "paper.pdf", "page": 6, "chunk_index": 1},
            ]],
            "distances": [[16.0, 23.0]],
        }

    def test_distance_keeps_matching_page_and_boundary(self):
        chunks = search_documents("paper topic", self.settings)
        self.assertEqual([(2, "paper result")], [(chunk.page, chunk.text) for chunk in chunks])
        self.assertIn("distances", self.collection.query.call_args.kwargs["include"])

    def test_nonempty_index_without_relevant_hit(self):
        self.collection.query.return_value["distances"] = [[28.0, 32.0]]
        result = search_pdf_index("pottery", self.settings)
        self.assertEqual([], result.chunks)
        self.assertFalse(result.index_empty)
        self.assertIn("没有找到相关 PDF 片段", result.no_hits_message)

        message = make_pdf_tool(self.settings).invoke({
            "type": "tool_call", "name": "search_pdf", "args": {"query": "pottery"}, "id": "pdf-search",
        })
        self.assertEqual([], message.artifact["evidence"])
        self.assertEqual(result.no_hits_message, message.artifact["status"])

    def test_empty_index_skips_embedding(self):
        self.collection.count.return_value = 0
        result = search_pdf_index("pottery", self.settings)
        self.assertEqual([], result.chunks)
        self.assertTrue(result.index_empty)
        self.assertIn("索引为空", result.no_hits_message)
        self.embedding.assert_not_called()

    def test_e5_prefixes_queries_and_passages_without_changing_stored_text(self):
        settings = replace(self.settings, embedding_model="intfloat/multilingual-e5-large")
        search_documents("流体天线", settings)
        self.embedding.return_value.embed.assert_called_once_with(["query: 流体天线"])

        chunk = PdfChunk("test", "paper.pdf", 1, 1, "Fluid antennas")
        self.collection.get.return_value = {"ids": []}
        self.embedding.return_value.embed.side_effect = None
        self.embedding.return_value.embed.return_value = [SimpleNamespace(tolist=lambda: [3.0, 4.0])]
        self.assertEqual((1, 0), index_pdf_chunks([chunk], settings))
        self.embedding.return_value.embed.assert_called_with(["passage: Fluid antennas"], batch_size=16)
        self.assertEqual(["Fluid antennas"], self.collection.upsert.call_args.kwargs["documents"])
        self.assertEqual([[0.6, 0.8]], self.collection.upsert.call_args.kwargs["embeddings"])

    def test_cli_distinguishes_empty_index_from_unrelated_query(self):
        self.collection.query.return_value["distances"] = [[28.0, 32.0]]
        with patch("sys.argv", ["researchmate", "search", "pottery"]), patch(
            "researchmate.cli.load_settings", return_value=self.settings
        ):
            for count, message in ((2, "没有找到相关 PDF 片段"), (0, "索引为空")):
                self.collection.count.return_value = count
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(0, main())
                self.assertIn(message, output.getvalue())

    def _parent_hits(self):
        settings = replace(self.settings, pdf_chunking_strategy=PARENT_CHILD_STRATEGY)
        first = PdfChunk("paper", "paper.pdf", 2, 1, "Complete first parent.", PARENT_CHILD_STRATEGY)
        second = PdfChunk("paper", "paper.pdf", 2, 2, "Complete second parent.", PARENT_CHILD_STRATEGY)
        children = [
            PdfChunk("paper", "paper.pdf", 2, index, "child text", PARENT_CHILD_STRATEGY, parent=parent)
            for parent, count in ((first, 4), (second, 1))
            for index in range(1, count + 1)
        ]
        self.collection.count.return_value = len(children)
        self.collection.query.side_effect = lambda **kwargs: {
            "metadatas": [[_chunk_metadata(child) for child in children[:kwargs["n_results"]]]],
            "distances": [[1.0, 2.0, 3.0, 4.0, 5.0][:kwargs["n_results"]]],
        }
        return settings, first, second

    def test_parent_search_expands_child_pool_and_returns_original_parent_text(self):
        settings, first, second = self._parent_hits()
        self.assertEqual([first, second], search_documents("topic", settings, top_k=2))
        self.assertEqual([4, 5], [call.kwargs["n_results"] for call in self.collection.query.call_args_list])
        message = make_pdf_tool(settings).invoke({
            "type": "tool_call", "name": "search_pdf", "args": {"query": "topic"}, "id": "pdf-search",
        })
        self.assertEqual([first.source_id, second.source_id], [item["source_id"] for item in message.artifact["evidence"]])
        self.assertEqual(first.text, message.artifact["evidence"][0]["content"])

    def test_cross_encoder_reranks_same_five_parents_before_cutoff(self):
        settings, first, second = self._parent_hits()
        settings = replace(settings, pdf_rerank_model="test-cross-encoder")
        parents = [first, second] + [
            PdfChunk("paper", "paper.pdf", 3, index, f"Parent {index}", PARENT_CHILD_STRATEGY)
            for index in range(1, 4)
        ]
        with patch("researchmate.retrieval._retrieve_parents", return_value=parents) as retrieve, patch(
            "researchmate.retrieval._cross_encoder"
        ) as encoder:
            encoder.return_value.rerank.return_value = [0.2, 0.1, 0.9, 0.9, 0.4]
            actual = search_documents("原始问题", settings, top_k=3, keyword_query="keywords")
            self.assertEqual([parents[2], parents[3], parents[4]], actual)
            self.assertEqual(5, retrieve.call_args.args[-1])
            encoder.return_value.rerank.assert_called_once_with("原始问题", [parent.text for parent in parents])
            result = make_pdf_tool(settings).invoke({
                "type": "tool_call", "name": "search_pdf", "args": {"query": "原始问题"}, "id": "search",
            })
            self.assertEqual([p.source_id for p in actual], [row["source_id"] for row in result.artifact["evidence"]])
            with self.assertRaisesRegex(ValueError, "最多为 5"):
                search_documents("原始问题", settings, top_k=6)

    def test_parent_scoring_uses_parent_rank_and_rejects_flat_labels(self):
        settings, first, second = self._parent_hits()
        case = {
            "id": "parent-test", "question": "topic", "pdf_unit": "parent",
            "relevance": {"pdf": {second.source_id: 3}},
        }
        with patch("researchmate.config.load_settings", return_value=settings):
            traces = capture([case], "pdf-retrieval", top_k=2)
        self.assertEqual([first.source_id, second.source_id], [item["source_id"] for item in traces[0]["contexts"]])
        ranked = score([case], traces, 2)["retrieval"]["pdf"]
        self.assertEqual(1, ranked["recall@2"]["mean"])
        self.assertEqual(0.5, ranked["precision@2"]["mean"])
        self.assertEqual(0.5, ranked["mrr"]["mean"])
        with self.assertRaisesRegex(ValueError, "不同的评估单位"):
            score([{**case, "pdf_unit": "chunk"}], traces, 2)

    def test_bm25_uses_english_keywords_and_deduplicates_parent_hits(self):
        settings, first, second = self._parent_hits()
        settings = replace(settings, pdf_retrieval_mode="bm25")
        self.collection.get.return_value = {
            "documents": ["fluid antenna", "fluid antenna", "fluid antenna diversity"],
            "metadatas": [_chunk_metadata(PdfChunk(
                "paper", "paper.pdf", 2, index, "text", PARENT_CHILD_STRATEGY, parent=parent,
            )) for index, parent in enumerate((first, first, second), start=1)],
        }
        self.assertEqual([], search_documents("流体天线", settings))
        actual = search_documents("流体天线", settings, keyword_query='fluid antenna" (')
        self.assertCountEqual([first, second], actual)
        self.embedding.assert_not_called()

    def test_hybrid_fuses_common_parent_and_keeps_keyword_only_parent(self):
        settings, first, second = self._parent_hits()
        settings = replace(settings, pdf_retrieval_mode="hybrid")
        third = PdfChunk("paper", "paper.pdf", 3, 1, "Third parent", PARENT_CHILD_STRATEGY)
        self.collection.get.return_value = {
            "documents": ["fluid antenna", "fluid antenna diversity"],
            "metadatas": [_chunk_metadata(PdfChunk(
                "paper", "paper.pdf", page, 1, "text", PARENT_CHILD_STRATEGY, parent=parent,
            )) for page, parent in ((2, second), (3, third))],
        }
        parents = search_documents("流体天线", settings, top_k=3, keyword_query="fluid antenna")
        self.assertEqual(second, parents[0])
        self.assertCountEqual([first, second, third], parents)
        self.assertEqual([first, second], search_documents("流体天线", settings, top_k=3))

    @patch("researchmate.config.load_dotenv")
    def test_distance_config_accepts_only_finite_nonnegative_values(self, _):
        with patch.dict(os.environ, {"PDF_MAX_DISTANCE": "12.5"}):
            self.assertEqual(12.5, load_settings().pdf_max_distance)
        for invalid in ("nan", "inf", "-1", "invalid"):
            with self.subTest(invalid=invalid), patch.dict(os.environ, {"PDF_MAX_DISTANCE": invalid}):
                with self.assertRaisesRegex(ValueError, "PDF_MAX_DISTANCE"):
                    load_settings()


if __name__ == "__main__":
    unittest.main()
