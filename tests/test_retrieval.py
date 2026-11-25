import io
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from researchmate.cli import main
from researchmate.config import DEFAULT_EMBEDDING_MODEL, Settings, load_settings
from researchmate.retrieval import make_pdf_tool, search_documents, search_pdf_index


class PdfSearchTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(None, None, DEFAULT_EMBEDDING_MODEL, None, Path("unused"))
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
